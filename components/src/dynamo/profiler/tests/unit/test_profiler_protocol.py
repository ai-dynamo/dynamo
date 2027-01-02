# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for profiler config_modifiers/protocol helpers."""

import copy
import errno
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.planner,
    pytest.mark.parallel,
]

try:
    from dynamo.profiler.utils.config_modifiers import CONFIG_MODIFIERS
    from dynamo.profiler.utils.config_modifiers.parallelization_mapping import (
        PickedParallelConfig,
    )
    from dynamo.profiler.utils.config_modifiers.protocol import (  # noqa: F401
        BaseConfigModifier,
    )
    from dynamo.profiler.utils.config_modifiers.sglang import (
        _normalize_prefill_dp_limits,
    )
    from dynamo.profiler.utils.defaults import (
        DYNAMO_RUN_DEFAULT_PORT,
        EngineType,
        SearchStrategy,
    )
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )
    from dynamo.profiler.utils.dgdr_v1beta1_types import (
        DynamoGraphDeploymentRequestSpec,
        OverridesSpec,
    )
    from dynamo.profiler.utils.model_info import (
        model_ref_allows_implicit_trust_remote_code,
    )
    from dynamo.profiler.utils.profile_common import ProfilerOperationalConfig
except ImportError:
    pytest.skip("dynamo.llm bindings not available", allow_module_level=True)


@pytest.fixture(autouse=True)
def dgdr_name_env(monkeypatch):
    """Set DGDR_NAME so _validate_dgd_service_name_lengths runs in tests."""
    monkeypatch.setenv("DGDR_NAME", "test-dgdr")


def _components_by_name(config: dict) -> dict[str, dict]:
    return {
        component["name"]: component
        for component in config.get("spec", {}).get("components", [])
    }


def _component_by_type(config: dict, component_type: str) -> dict:
    return next(
        component
        for component in config["spec"]["components"]
        if component.get("type") == component_type
    )


def _main_container(component: dict) -> dict:
    return next(
        container
        for container in component["podTemplate"]["spec"]["containers"]
        if container.get("name") == "main"
    )


def _pod_spec(component: dict) -> dict:
    return component["podTemplate"]["spec"]


def _worker_components(config: dict) -> list[dict]:
    return [
        component
        for component in config["spec"]["components"]
        if component.get("type") in {"worker", "prefill", "decode"}
    ]


def _make_component(
    name: str,
    component_type: str,
    *,
    args: list[str] | None = None,
    image: str | None = None,
    command: list[str] | None = None,
) -> dict:
    container = {"name": "main", "args": args or []}
    if image is not None:
        container["image"] = image
    if command is not None:
        container["command"] = command
    return {
        "name": name,
        "type": component_type,
        "podTemplate": {"spec": {"containers": [container]}},
    }


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_build_dgd_config_preserves_type_meta(backend: str, mode: str) -> None:
    dgd_config = CONFIG_MODIFIERS[backend].build_dgd_config(
        mode=mode,
        model_name="test/model",
        image=f"example/{backend}:test",
    )

    assert dgd_config["apiVersion"] == "nvidia.com/v1beta1"
    assert dgd_config["kind"] == "DynamoGraphDeployment"


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize(
    "args",
    [
        ["--http-port", "9000"],
        ["--http-port=9000"],
        ["--http-port", "8000", "--http-port=9000"],
        ["--http-port=8000", "--http-port", "9000"],
        ["--http-port", "8000", "--http-port", "9000"],
    ],
)
def test_get_port_preserves_frontend_cli_port(backend: str, args: list[str]) -> None:
    config = {
        "metadata": {"name": "test"},
        "spec": {"components": [_make_component("Frontend", "frontend", args=args)]},
    }

    assert CONFIG_MODIFIERS[backend].get_port(config) == 9000


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--http-port"],
        ["--http-port", "9000", "--http-port"],
        ["--http-port=invalid"],
        ["--http-port", "invalid"],
    ],
)
def test_get_port_defaults_when_port_is_unavailable(
    backend: str, args: list[str]
) -> None:
    config = {
        "metadata": {"name": "test"},
        "spec": {"components": [_make_component("Frontend", "frontend", args=args)]},
    }

    assert CONFIG_MODIFIERS[backend].get_port(config) == DYNAMO_RUN_DEFAULT_PORT


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_get_port_defaults_when_frontend_has_no_main_container(backend: str) -> None:
    config = {
        "metadata": {"name": "test"},
        "spec": {
            "components": [
                {
                    "name": "Frontend",
                    "type": "frontend",
                    "podTemplate": {"spec": {"containers": []}},
                }
            ]
        },
    }

    assert CONFIG_MODIFIERS[backend].get_port(config) == DYNAMO_RUN_DEFAULT_PORT


def test_dgd_serialization_omits_unset_optional_fields() -> None:
    from dynamo.profiler.utils.config import Config

    config = Config.model_validate(
        {
            "metadata": {"name": "test"},
            "spec": {
                "components": [
                    {
                        "name": "worker",
                        "type": "worker",
                        "podTemplate": {
                            "spec": {"containers": [{"name": "main", "image": "x"}]}
                        },
                    }
                ]
            },
        }
    )

    dumped = config.model_dump()
    component = dumped["spec"]["components"][0]
    main = component["podTemplate"]["spec"]["containers"][0]

    assert "namespace" not in dumped["metadata"]
    assert "scalingAdapter" not in component
    assert "multinode" not in component
    assert "resources" not in main
    assert config.model_dump(exclude_none=False)["metadata"]["namespace"] is None


@pytest.mark.parametrize(
    ("backend", "worker_name"),
    [
        ("vllm", "worker"),
        ("sglang", "decode"),
        ("trtllm", "TRTLLMWorker"),
    ],
)
def test_aggregate_worker_lookup_resolves_generic_component(
    backend: str, worker_name: str
) -> None:
    from dynamo.planner.config.defaults import SubComponentType
    from dynamo.profiler.utils.config import Config, get_worker_component_from_config

    config = Config.model_validate(CONFIG_MODIFIERS[backend].load_default_config("agg"))

    for component_type in (SubComponentType.PREFILL, SubComponentType.DECODE):
        worker = get_worker_component_from_config(config, backend, component_type)
        assert worker.name == worker_name


@pytest.mark.parametrize(
    ("backend", "worker_name"),
    [
        ("vllm", "worker"),
        ("sglang", "decode"),
        ("trtllm", "TRTLLMWorker"),
    ],
)
@pytest.mark.parametrize("target", [EngineType.PREFILL, EngineType.DECODE])
def test_convert_aggregate_template_preserves_single_worker(
    backend: str, worker_name: str, target: EngineType
) -> None:
    modifier = CONFIG_MODIFIERS[backend]
    config = modifier.load_default_config("agg")
    config["spec"]["components"].append(_make_component("Planner", "planner"))
    _worker_components(config)[0]["replicas"] = 4

    converted = modifier.convert_config(config, target=target)
    workers = _worker_components(converted)

    assert len(workers) == 1
    assert workers[0]["name"] == worker_name
    assert workers[0]["type"] == "decode"
    assert workers[0]["replicas"] == 1
    assert [component["name"] for component in converted["spec"]["components"]] == [
        "Frontend",
        worker_name,
    ]


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
@pytest.mark.parametrize(
    ("target", "kept_role"),
    [(EngineType.PREFILL, "prefill"), (EngineType.DECODE, "decode")],
)
def test_convert_disagg_template_selects_profiled_worker(
    backend: str, target: EngineType, kept_role: str
) -> None:
    modifier = CONFIG_MODIFIERS[backend]
    config = modifier.load_default_config("disagg")
    config["spec"]["components"].insert(1, _make_component("Planner", "planner"))
    for worker in _worker_components(config):
        worker["replicas"] = 3
        _main_container(worker)["image"] = f"example/{worker['type']}:test"
    original_names = [component["name"] for component in config["spec"]["components"]]

    converted = modifier.convert_config(config, target=target)
    workers = _worker_components(converted)

    assert len(workers) == 1
    assert workers[0]["name"] == "decode"
    assert workers[0]["type"] == "decode"
    assert workers[0]["replicas"] == 1
    assert _main_container(workers[0])["image"] == f"example/{kept_role}:test"
    assert [component["name"] for component in converted["spec"]["components"]] == [
        name for name in original_names if name not in {"Planner", "prefill"}
    ]


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
@pytest.mark.parametrize(
    ("target", "missing_role"),
    [(EngineType.PREFILL, "prefill"), (EngineType.DECODE, "decode")],
)
def test_convert_rejects_missing_worker(
    backend: str, target: EngineType, missing_role: str
) -> None:
    from dynamo.planner.config.backend_components import WORKER_COMPONENT_NAMES

    modifier = CONFIG_MODIFIERS[backend]
    config = modifier.load_default_config("disagg")
    config["spec"]["components"] = [
        component
        for component in config["spec"]["components"]
        if component.get("type") != missing_role
    ]
    names = WORKER_COMPONENT_NAMES[backend]
    expected_name = (
        names.prefill_worker_k8s_name
        if missing_role == "prefill"
        else names.decode_worker_k8s_name
    )

    with pytest.raises(
        ValueError, match=f"^Missing {missing_role} component '{expected_name}'$"
    ):
        modifier.convert_config(copy.deepcopy(config), target=target)

    if backend == "trtllm":
        with pytest.raises(NotImplementedError, match="MoE model support"):
            modifier.convert_config(config, target=target, is_moe_model=True)


def test_convert_vllm_disagg_decode_removes_disaggregation_role() -> None:
    modifier = CONFIG_MODIFIERS["vllm"]
    config = modifier.load_default_config("disagg")
    decode_args = _main_container(_component_by_type(config, "decode"))["args"]
    decode_args.extend(
        [
            "--disaggregation-mode=decode",
            "--disaggregation-mode",
            "decode",
            "--kv-transfer-config",
            '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}',
        ]
    )

    converted = modifier.convert_config(config, target=EngineType.DECODE)
    workers = _worker_components(converted)
    converted_args = _main_container(workers[0])["args"]

    assert len(workers) == 1
    assert workers[0]["type"] == "decode"
    assert "--disaggregation-mode" not in converted_args
    assert not any(arg.startswith("--disaggregation-mode=") for arg in converted_args)
    assert converted_args[converted_args.index("--kv-transfer-config") + 1] == (
        '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    )


def test_build_dgd_config_vllm_disagg_restores_runtime_args() -> None:
    """AIC tuning args must not remove Dynamo's vLLM disaggregation contract."""
    modifier = CONFIG_MODIFIERS["vllm"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/vllm:test",
        prefill_cli_args=["--tensor-parallel-size", "2"],
        decode_cli_args=["--tensor-parallel-size", "4"],
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]
    decode_args = _main_container(_component_by_type(dgd_config, "decode"))["args"]

    assert prefill_args[prefill_args.index("--tensor-parallel-size") + 1] == "2"
    assert prefill_args[prefill_args.index("--disaggregation-mode") + 1] == "prefill"
    assert (
        prefill_args[prefill_args.index("--kv-transfer-config") + 1]
        == '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
    )
    assert decode_args[decode_args.index("--tensor-parallel-size") + 1] == "4"
    assert decode_args[decode_args.index("--disaggregation-mode") + 1] == "decode"
    assert (
        decode_args[decode_args.index("--kv-transfer-config") + 1]
        == '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    )


def test_build_dgd_config_vllm_disagg_preserves_explicit_kv_config() -> None:
    """An explicit connector remains authoritative while worker roles are canonical."""
    custom_prefill_kv_config = '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cpu"}'
    custom_decode_kv_config = '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_buffer_device":"cpu"}'
    modifier = CONFIG_MODIFIERS["vllm"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/vllm:test",
        prefill_cli_args=[
            "--disaggregation-mode=decode",
            f"--kv-transfer-config '{custom_prefill_kv_config}'",
        ],
        decode_cli_args=[
            "--disaggregation-mode",
            "prefill",
            f"--kv-transfer-config '{custom_decode_kv_config}'",
        ],
    )

    prefill_args = next(
        _main_container(component)["args"]
        for component in dgd_config["spec"]["components"]
        if component.get("type") == "prefill"
    )
    decode_args = next(
        _main_container(component)["args"]
        for component in dgd_config["spec"]["components"]
        if component.get("type") == "decode"
    )

    for args in (prefill_args, decode_args):
        assert not any(arg.startswith("--disaggregation-mode=") for arg in args)
    assert prefill_args.count("--disaggregation-mode") == 1
    assert prefill_args[prefill_args.index("--disaggregation-mode") + 1] == "prefill"
    assert prefill_args.count("--kv-transfer-config") == 1
    assert (
        prefill_args[prefill_args.index("--kv-transfer-config") + 1]
        == custom_prefill_kv_config
    )
    assert decode_args.count("--disaggregation-mode") == 1
    assert decode_args[decode_args.index("--disaggregation-mode") + 1] == "decode"
    assert decode_args.count("--kv-transfer-config") == 1
    assert (
        decode_args[decode_args.index("--kv-transfer-config") + 1]
        == custom_decode_kv_config
    )


def test_build_dgd_config_vllm_disagg_removes_legacy_role_flags() -> None:
    """AIC legacy role flags must not reach the vLLM backend CLI."""
    modifier = CONFIG_MODIFIERS["vllm"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/vllm:test",
        prefill_cli_args=["--is-prefill-worker", "--is-decode-worker"],
        decode_cli_args=["--is-prefill-worker", "--is-decode-worker"],
    )

    prefill_args = next(
        _main_container(component)["args"]
        for component in dgd_config["spec"]["components"]
        if component.get("type") == "prefill"
    )
    decode_args = next(
        _main_container(component)["args"]
        for component in dgd_config["spec"]["components"]
        if component.get("type") == "decode"
    )

    for args, expected_mode in ((prefill_args, "prefill"), (decode_args, "decode")):
        assert "--is-prefill-worker" not in args
        assert "--is-decode-worker" not in args
        assert args.count("--disaggregation-mode") == 1
        assert args[args.index("--disaggregation-mode") + 1] == expected_mode


@pytest.mark.parametrize("backend", ["sglang", "trtllm"])
def test_build_dgd_config_disagg_sets_canonical_worker_roles(backend: str) -> None:
    """AIC tuning args replace blueprint args, so the worker role is re-applied."""
    modifier = CONFIG_MODIFIERS[backend]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image=f"example/{backend}:test",
        prefill_cli_args=["--tensor-parallel-size", "1"],
        decode_cli_args=["--disaggregation-mode=prefill"],
    )

    for component_type in ("prefill", "decode"):
        args = _main_container(_component_by_type(dgd_config, component_type))["args"]
        assert not any(arg.startswith("--disaggregation-mode=") for arg in args)
        assert args.count("--disaggregation-mode") == 1
        assert args[args.index("--disaggregation-mode") + 1] == component_type


def test_build_dgd_config_trtllm_disagg_restores_runtime_args() -> None:
    modifier = CONFIG_MODIFIERS["trtllm"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/trtllm:test",
        prefill_cli_args=["--tensor-parallel-size", "1"],
        decode_cli_args=["--tensor-parallel-size", "2"],
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]
    decode_args = _main_container(_component_by_type(dgd_config, "decode"))["args"]

    assert prefill_args.count("--publish-kv-events") == 1
    assert "--publish-kv-events" not in decode_args


@pytest.mark.parametrize(
    "prefill_kv_event_flag",
    [
        "--no-publish-kv-events",
        "--no-publish-events-and-metrics",
        "--publish-events-and-metrics",
    ],
)
def test_build_dgd_config_trtllm_disagg_preserves_explicit_kv_events(
    prefill_kv_event_flag: str,
) -> None:
    modifier = CONFIG_MODIFIERS["trtllm"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/trtllm:test",
        prefill_cli_args=[prefill_kv_event_flag],
        decode_cli_args=["--publish-kv-events"],
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]
    decode_args = _main_container(_component_by_type(dgd_config, "decode"))["args"]

    assert prefill_kv_event_flag in prefill_args
    assert "--publish-kv-events" not in prefill_args
    assert decode_args.count("--publish-kv-events") == 1


def test_build_dgd_config_sglang_disagg_restores_runtime_args() -> None:
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/sglang:test",
        prefill_cli_args=["--tensor-parallel-size", "1"],
        decode_cli_args=["--tensor-parallel-size", "2"],
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]
    decode_args = _main_container(_component_by_type(dgd_config, "decode"))["args"]

    blueprint_args = _main_container(
        _component_by_type(modifier.load_default_config(mode="disagg"), "prefill")
    )["args"]
    blueprint_port = blueprint_args[
        blueprint_args.index("--disaggregation-bootstrap-port") + 1
    ]

    for args in (prefill_args, decode_args):
        assert args[args.index("--disaggregation-transfer-backend") + 1] == "nixl"
        assert args.count("--disaggregation-bootstrap-port") == 1
        assert args[args.index("--disaggregation-bootstrap-port") + 1] == blueprint_port
        assert args[args.index("--host") + 1] == "0.0.0.0"


def test_build_dgd_config_sglang_disagg_preserves_explicit_runtime_args() -> None:
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="example/sglang:test",
        prefill_cli_args=[
            "--disaggregation-transfer-backend=mooncake",
            "--disaggregation-bootstrap-port=30001",
            "--host=::",
        ],
        decode_cli_args=[
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-bootstrap-port",
            "30001",
        ],
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]
    decode_args = _main_container(_component_by_type(dgd_config, "decode"))["args"]

    assert "--disaggregation-transfer-backend" not in prefill_args
    assert "--disaggregation-transfer-backend=mooncake" in prefill_args
    assert "--disaggregation-bootstrap-port" not in prefill_args
    assert "--disaggregation-bootstrap-port=30001" in prefill_args
    assert "--host" not in prefill_args
    assert "--host=::" in prefill_args
    assert decode_args.count("--disaggregation-transfer-backend") == 1
    assert (
        decode_args[decode_args.index("--disaggregation-transfer-backend") + 1]
        == "mooncake"
    )
    assert decode_args.count("--disaggregation-bootstrap-port") == 1
    assert (
        decode_args[decode_args.index("--disaggregation-bootstrap-port") + 1] == "30001"
    )


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_build_dgd_config_vllm_drops_generated_max_model_len(mode: str) -> None:
    """A generated context cap would pin the deployment to one target ISL/OSL."""
    modifier = CONFIG_MODIFIERS["vllm"]
    worker_args = [
        "--max-model-len",
        "6500",
        "--tensor-parallel-size",
        "2",
        "--max-model-len=6500",
    ]
    dgd_config = modifier.build_dgd_config(
        mode=mode,
        model_name="test/model",
        image="example/vllm:test",
        prefill_cli_args=list(worker_args),
        decode_cli_args=list(worker_args),
        agg_cli_args=list(worker_args),
    )

    workers = _worker_components(dgd_config)
    assert workers
    for worker in workers:
        args = _main_container(worker)["args"]
        assert not any(str(arg).startswith("--max-model-len") for arg in args)
        assert args[args.index("--tensor-parallel-size") + 1] == "2"


def test_materialize_dgd_keeps_overridden_max_model_len() -> None:
    """An explicit context cap is merged after generation and stays intact."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    modifier = CONFIG_MODIFIERS["vllm"]
    blueprint = modifier.build_dgd_config(
        mode="agg",
        model_name="test/model",
        image="example/vllm:test",
        agg_cli_args=["--max-model-len", "6500", "--tensor-parallel-size", "1"],
    )

    def _fake_apply_dgd_overrides(dgd_config: dict, overrides: dict) -> dict:
        merged = copy.deepcopy(dgd_config)
        for component in merged["spec"]["components"]:
            if component.get("type") in ("worker", "prefill", "decode"):
                _main_container(component)["args"] += ["--max-model-len", "4096"]
        return merged

    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.apply_dgd_overrides",
            side_effect=_fake_apply_dgd_overrides,
        ),
        patch(
            "dynamo.profiler.utils.config_modifiers.vllm.get_model_context_length",
            return_value=8192,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=False,
        ),
    ):
        result = materialize_dgd(
            blueprint,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            override={"spec": {"services": {}}},
            runtime_backend="vllm",
            model_name_or_path="test/model",
        )

    workers = _worker_components(result)
    assert workers
    for worker in workers:
        args = _main_container(worker)["args"]
        assert args[args.index("--max-model-len") + 1] == "4096"


def test_build_dgd_config_shapes_multinode_worker_resources() -> None:
    """DP-only workers keep per-node GPU shaping without multinode inflation."""
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="Qwen/Qwen3-30B-A3B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.1.1",
        prefill_cli_args=["--max-running-requests", "1"],
        prefill_replicas=1,
        prefill_gpus=1,
        decode_cli_args=["--data-parallel-size", "16"],
        decode_replicas=1,
        decode_gpus=16,
        num_gpus_per_node=8,
    )

    decode_component = _component_by_type(dgd_config, "decode")
    decode_args = _main_container(decode_component)["args"]
    assert decode_args[decode_args.index("--data-parallel-size") + 1] == "16"
    assert "--attn-dp-size" not in decode_args
    assert (
        _main_container(decode_component)["resources"]["limits"]["nvidia.com/gpu"]
        == "8"
    )
    assert decode_component.get("multinode") is None


def test_build_dgd_config_vllm_dep_keeps_multinode_worker_resources() -> None:
    """vLLM engine-managed DP ranks remain one multinode worker."""
    modifier = CONFIG_MODIFIERS["vllm"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="test/model",
        image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.1.1",
        prefill_cli_args=[
            "--tensor-parallel-size",
            "1",
            "--pipeline-parallel-size",
            "1",
            "--data-parallel-size",
            "16",
            "--enable-expert-parallel",
        ],
        prefill_replicas=1,
        prefill_gpus=16,
        decode_cli_args=["--tensor-parallel-size", "8"],
        decode_replicas=1,
        decode_gpus=8,
        num_gpus_per_node=8,
    )

    prefill_component = _component_by_type(dgd_config, "prefill")
    prefill_container = _main_container(prefill_component)
    prefill_args = prefill_container["args"]

    assert prefill_args[prefill_args.index("--tensor-parallel-size") + 1] == "1"
    assert prefill_args[prefill_args.index("--pipeline-parallel-size") + 1] == "1"
    assert prefill_args[prefill_args.index("--data-parallel-size") + 1] == "16"
    assert prefill_container["resources"]["limits"]["nvidia.com/gpu"] == "8"
    assert prefill_component["multinode"] == {"nodeCount": 2}


@pytest.mark.parametrize("setter_name", ["set_config_tp_size", "set_config_tep_size"])
def test_vllm_parallel_setters_place_from_final_args(setter_name: str) -> None:
    """vLLM setters must not size placement from stale template arguments."""
    modifier = CONFIG_MODIFIERS["vllm"]
    config = modifier.load_default_config(mode="agg")
    worker = _component_by_type(config, "worker")
    _main_container(worker)["args"] = [
        "--tensor-parallel-size",
        "1",
    ]

    result = getattr(modifier, setter_name)(
        config,
        16,
        num_gpus_per_node=8,
    )

    worker = _component_by_type(result, "worker")
    args = _main_container(worker)["args"]
    assert args[args.index("--tensor-parallel-size") + 1] == "16"
    assert _main_container(worker)["resources"]["limits"]["nvidia.com/gpu"] == "8"
    assert worker["multinode"] == {"nodeCount": 2}


@pytest.mark.parametrize("setter_name", ["set_config_tp_size", "set_config_tep_size"])
def test_vllm_parallel_setters_preserve_pipeline_parallel_placement(
    setter_name: str,
) -> None:
    """DP=1 must not hide pipeline-parallel ranks from placement sizing."""
    modifier = CONFIG_MODIFIERS["vllm"]
    config = modifier.load_default_config(mode="agg")
    worker = _component_by_type(config, "worker")
    _main_container(worker)["args"] = [
        "--tensor-parallel-size",
        "8",
        "--pipeline-parallel-size",
        "2",
        "--data-parallel-size",
        "1",
    ]

    result = getattr(modifier, setter_name)(
        config,
        8,
        num_gpus_per_node=8,
    )

    worker = _component_by_type(result, "worker")
    args = _main_container(worker)["args"]
    assert args[args.index("--tensor-parallel-size") + 1] == "8"
    assert args[args.index("--pipeline-parallel-size") + 1] == "2"
    assert args[args.index("--data-parallel-size") + 1] == "1"
    assert _main_container(worker)["resources"]["limits"]["nvidia.com/gpu"] == "8"
    assert worker["multinode"] == {"nodeCount": 2}


@pytest.mark.parametrize(
    "setter_name",
    ["set_config_tp_size", "set_config_tep_size", "set_config_dep_size"],
)
def test_sglang_parallel_setters_place_from_final_args(setter_name: str) -> None:
    """SGLang setters must not size placement from stale template arguments."""
    modifier = CONFIG_MODIFIERS["sglang"]
    config = modifier.load_default_config(mode="agg")
    worker = _component_by_type(config, "worker")
    _main_container(worker)["args"] = ["--tp", "1"]

    result = getattr(modifier, setter_name)(
        config,
        16,
        num_gpus_per_node=8,
    )

    worker = _component_by_type(result, "worker")
    args = _main_container(worker)["args"]
    assert args[args.index("--tp") + 1] == "16"
    assert _main_container(worker)["resources"]["limits"]["nvidia.com/gpu"] == "8"
    assert worker["multinode"] == {"nodeCount": 2}


def test_build_dgd_config_sglang_prefill_mrr_one_sets_dp_safe_cuda_graph_bs() -> None:
    """SGLang prefill capture bs must remain valid with DP attention."""
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="Qwen/Qwen3-30B-A3B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.2.0-post.1",
        prefill_cli_args=[
            "--tensor-parallel-size",
            "2",
            "--data-parallel-size",
            "2",
            "--max-running-requests",
            "1",
            "--max-prefill-tokens",
            "5500",
            "--enable-dp-attention",
        ],
        prefill_replicas=2,
        prefill_gpus=4,
        decode_cli_args=[
            "--max-running-requests",
            "512",
            "--cuda-graph-bs-decode",
            "1",
        ],
        decode_replicas=2,
        decode_gpus=8,
        num_gpus_per_node=8,
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]

    assert prefill_args.count("--max-running-requests") == 1
    assert prefill_args[prefill_args.index("--max-running-requests") + 1] == "2"
    assert prefill_args.count("--cuda-graph-bs-decode") == 1
    assert prefill_args[prefill_args.index("--cuda-graph-bs-decode") + 1] == "2"


@pytest.mark.parametrize(
    "prefill_args",
    [
        ["--enable-dp-attention", "--max-running-requests=2"],
        ["--dp-size=4", "--max-running-requests=2"],
        ["--dp-size=2", "--enable-dp-attention", "--max-running-requests=2"],
    ],
)
def test_sglang_prefill_dp_limits_leave_safe_args_unchanged(
    prefill_args: list[str],
) -> None:
    assert _normalize_prefill_dp_limits(prefill_args) == prefill_args


def test_sglang_prefill_dp_limits_normalize_shell_joined_args() -> None:
    args = [
        "--dp 2",
        "--enable-dp-attention",
        "--max-running-requests 1",
    ]

    normalized = _normalize_prefill_dp_limits(args)

    assert "--max-running-requests 1" not in normalized
    assert normalized.count("--max-running-requests") == 1
    assert normalized[normalized.index("--max-running-requests") + 1] == "2"
    assert normalized[normalized.index("--cuda-graph-bs-decode") + 1] == "2"


@pytest.mark.parametrize(
    ("prefill_args", "error"),
    [
        (
            ["--enable-dp-attention", "--dp-size=invalid"],
            "data parallel size must be an integer",
        ),
        (
            ["--enable-dp-attention", "--dp-size=0"],
            "data parallel size must be greater than zero",
        ),
        (
            ["--enable-dp-attention", "--max-running-requests=invalid"],
            "--max-running-requests must be an integer",
        ),
        (
            ["--enable-dp-attention", "--max-running-requests=0"],
            "--max-running-requests must be greater than zero",
        ),
    ],
)
def test_sglang_prefill_dp_limits_reject_invalid_explicit_values(
    prefill_args: list[str], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        _normalize_prefill_dp_limits(prefill_args)


def test_build_dgd_config_sglang_prefill_keeps_existing_cuda_graph_bs() -> None:
    """Do not duplicate an explicit CUDA graph batch-size setting."""
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="Qwen/Qwen3-30B-A3B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.2.0-post.1",
        prefill_cli_args=[
            "--max-running-requests",
            "1",
            "--cuda-graph-bs-decode=1",
        ],
        prefill_replicas=2,
        prefill_gpus=4,
        decode_cli_args=["--max-running-requests", "512"],
        decode_replicas=2,
        decode_gpus=8,
        num_gpus_per_node=8,
    )

    prefill_args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]

    cuda_graph_bs_args = [
        arg
        for arg in prefill_args
        if arg == "--cuda-graph-bs-decode" or arg.startswith("--cuda-graph-bs-decode=")
    ]
    assert cuda_graph_bs_args == ["--cuda-graph-bs-decode=1"]


@pytest.mark.parametrize(
    "mode, role", [("agg", "worker"), ("disagg", "decode"), ("disagg", "prefill")]
)
def test_build_dgd_config_sglang_renames_removed_cuda_graph_args(
    mode: str, role: str
) -> None:
    """Generated legacy CUDA graph flags must use names SGLang 0.5.21 accepts."""
    modifier = CONFIG_MODIFIERS["sglang"]
    worker_args = [
        "--max-running-requests",
        "96",
        "--cuda-graph-bs 1 2 16 16 96 88 104",
        "--cuda-graph-max-bs=128",
    ]
    dgd_config = modifier.build_dgd_config(
        mode=mode,
        model_name="Qwen/Qwen3-0.6B",
        image="example/sglang:test",
        agg_cli_args=list(worker_args),
        # MRR 1 makes prefill run its CUDA graph safety check after the rename.
        prefill_cli_args=["--max-running-requests", "1", *worker_args[2:]],
        decode_cli_args=list(worker_args),
    )

    args = _main_container(_component_by_type(dgd_config, role))["args"]

    assert "--cuda-graph-bs" not in args
    assert not any(arg.startswith("--cuda-graph-max-bs=") for arg in args)
    assert args.count("--cuda-graph-bs-decode") == 1
    start = args.index("--cuda-graph-bs-decode") + 1
    assert args[start : start + 7] == ["1", "2", "16", "16", "96", "88", "104"]
    assert "--cuda-graph-max-bs-decode=128" in args


@pytest.mark.parametrize(
    "mode, role", [("agg", "worker"), ("disagg", "decode"), ("disagg", "prefill")]
)
@pytest.mark.parametrize("runtime_version", ["1.6.2", "1.8.0-rc.1"])
def test_build_dgd_config_sglang_translates_removed_dp_attention_args(
    mode: str, role: str, runtime_version: str
) -> None:
    """Generated attention DP must use the target worker image's CLI."""
    modifier = CONFIG_MODIFIERS["sglang"]
    worker_args = [
        "--tensor-parallel-size",
        "4",
        "--data-parallel-size",
        "4",
        "--enable-dp-attention",
        "--max-running-requests",
        "512",
    ]
    dgd_config = modifier.build_dgd_config(
        mode=mode,
        model_name="Qwen/Qwen3-30B-A3B",
        image=f"nvcr.io/nvidia/ai-dynamo/sglang-runtime:{runtime_version}",
        agg_cli_args=list(worker_args),
        agg_gpus=4,
        prefill_cli_args=list(worker_args),
        prefill_gpus=4,
        decode_cli_args=list(worker_args),
        decode_gpus=4,
        num_gpus_per_node=8,
    )

    container = _main_container(_component_by_type(dgd_config, role))
    args = container["args"]

    assert container["image"].endswith(f":{runtime_version}")
    if runtime_version == "1.6.2":
        assert "--enable-dp-attention" in args
        assert args[args.index("--data-parallel-size") + 1] == "4"
        assert "--attn-dp-size" not in args
        return

    assert "--enable-dp-attention" not in args
    assert not any(
        arg == key or arg.startswith(f"{key}=")
        for arg in args
        for key in ("--data-parallel-size", "--dp-size", "--dp")
    )
    assert args.count("--attn-dp-size") == 1
    assert args[args.index("--attn-dp-size") + 1] == "4"
    assert args[args.index("--tensor-parallel-size") + 1] == "4"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "4"


@pytest.mark.parametrize(
    "mode, role", [("agg", "worker"), ("disagg", "decode"), ("disagg", "prefill")]
)
@pytest.mark.parametrize(
    "dp_args",
    [
        ["--dp-size="],
        ["--dp-size"],
        ["--dp-size", "bad"],
        ["--dp-size", "0"],
        ["--dp-size", "-1"],
    ],
)
def test_build_dgd_config_sglang_rejects_empty_dp_size_with_dp_attention(
    mode: str,
    role: str,
    dp_args: list[str],
) -> None:
    """Every worker role must reject a missing or invalid legacy DP width."""
    modifier = CONFIG_MODIFIERS["sglang"]
    worker_args = ["--enable-dp-attention", *dp_args]
    with pytest.raises(ValueError, match="SGLang data parallel size must"):
        modifier.build_dgd_config(
            mode=mode,
            model_name="Qwen/Qwen3-30B-A3B",
            image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-rc.1",
            agg_cli_args=worker_args if role == "worker" else [],
            prefill_cli_args=worker_args if role == "prefill" else [],
            decode_cli_args=worker_args if role == "decode" else [],
        )


@pytest.mark.parametrize(
    "mode, role", [("agg", "worker"), ("disagg", "decode"), ("disagg", "prefill")]
)
@pytest.mark.parametrize(
    "attn_args", [["--attn-dp-size", "1"], ["--attention-data-parallel-size=1"]]
)
def test_build_dgd_config_sglang_migrates_default_attention_dp(
    mode: str, role: str, attn_args: list[str]
) -> None:
    modifier = CONFIG_MODIFIERS["sglang"]
    worker_args = [
        "--tp-size",
        "4",
        "--dp-size",
        "4",
        "--enable-dp-attention",
        *attn_args,
    ]
    dgd_config = modifier.build_dgd_config(
        mode=mode,
        model_name="Qwen/Qwen3-30B-A3B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-rc.1",
        agg_cli_args=list(worker_args),
        agg_gpus=4,
        prefill_cli_args=list(worker_args),
        prefill_gpus=4,
        decode_cli_args=list(worker_args),
        decode_gpus=4,
    )
    container = _main_container(_component_by_type(dgd_config, role))
    args = container["args"]
    assert args[args.index("--attn-dp-size") + 1] == "4"
    assert "--dp-size" not in args
    assert "--enable-dp-attention" not in args
    assert args[args.index("--tp-size") + 1] == "4"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "4"


def test_build_dgd_config_sglang_legacy_default_attention_dp_prefill_limits() -> None:
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="Qwen/Qwen3-30B-A3B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.7.1",
        prefill_cli_args=[
            "--tp-size",
            "4",
            "--dp-size",
            "4",
            "--enable-dp-attention",
            "--attn-dp-size",
            "1",
            "--max-running-requests",
            "1",
        ],
        prefill_gpus=4,
    )
    args = _main_container(_component_by_type(dgd_config, "prefill"))["args"]
    assert "--enable-dp-attention" in args
    assert args[args.index("--dp-size") + 1] == "4"
    assert args[args.index("--attn-dp-size") + 1] == "1"
    assert args[args.index("--max-running-requests") + 1] == "4"
    assert args[args.index("--cuda-graph-bs-decode") + 1] == "4"


def test_build_dgd_config_sglang_preserves_explicit_attention_dp_replicas() -> None:
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="agg",
        model_name="Qwen/Qwen3-30B-A3B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-rc.1",
        agg_cli_args=[
            "--tp-size",
            "4",
            "--dp-size",
            "2",
            "--enable-dp-attention",
            "--attn-dp-size",
            "4",
        ],
        agg_gpus=8,
    )
    args = _main_container(_component_by_type(dgd_config, "worker"))["args"]
    assert args[args.index("--attn-dp-size") + 1] == "4"
    assert args[args.index("--dp-size") + 1] == "2"
    assert "--enable-dp-attention" not in args


@pytest.mark.parametrize(
    "mode, role", [("agg", "worker"), ("disagg", "decode"), ("disagg", "prefill")]
)
@pytest.mark.parametrize("runtime_version", ["1.6.2", "1.8.0-rc.1"])
def test_build_dgd_config_sglang_splits_removed_disable_cuda_graph(
    mode: str, role: str, runtime_version: str
) -> None:
    """SGLang 1.0.0 removed --disable-cuda-graph; emit both per-phase flags."""
    modifier = CONFIG_MODIFIERS["sglang"]
    worker_args = ["--max-running-requests", "1", "--disable-cuda-graph"]
    dgd_config = modifier.build_dgd_config(
        mode=mode,
        model_name="Qwen/Qwen3-0.6B",
        image=f"nvcr.io/nvidia/ai-dynamo/sglang-runtime:{runtime_version}",
        agg_cli_args=list(worker_args),
        prefill_cli_args=list(worker_args),
        decode_cli_args=list(worker_args),
    )

    args = _main_container(_component_by_type(dgd_config, role))["args"]

    if runtime_version == "1.6.2":
        assert "--disable-cuda-graph" in args
        assert "--disable-decode-cuda-graph" not in args
        assert "--disable-prefill-cuda-graph" not in args
        return

    assert "--disable-cuda-graph" not in args
    assert args.count("--disable-decode-cuda-graph") == 1
    assert args.count("--disable-prefill-cuda-graph") == 1
    # With CUDA graphs off, prefill needs no safe capture batch size.
    assert "--cuda-graph-bs-decode" not in args


@pytest.mark.parametrize(
    "attention_args",
    [
        ["--attn-dp-size", "4", "--attention-data-parallel-size", "4"],
        ["--attn-dp-size=4", "--attention-data-parallel-size=4"],
        [
            "--attn-dp-size",
            "2",
            "--attn-dp-size",
            "4",
            "--attention-data-parallel-size",
            "2",
            "--attention-data-parallel-size",
            "4",
            "--enable-dp-attention",
            "--enable-dp-attention",
        ],
    ],
)
@pytest.mark.parametrize("setter", ["set_config_tp_size", "set_config_tep_size"])
def test_sglang_tp_setter_clears_attention_dp(
    attention_args: list[str], setter: str
) -> None:
    """Pure TP must not keep attention DP from a translated config."""
    modifier = CONFIG_MODIFIERS["sglang"]
    config = modifier.load_default_config(mode="disagg")
    component = _component_by_type(config, "decode")
    _main_container(component)["args"] = [
        "--tp",
        "4",
        *attention_args,
    ]

    if setter == "set_config_tp_size":
        result = modifier.set_config_tp_size(config, tp_size=2, num_gpus_per_node=8)
    else:
        result = modifier.set_config_tep_size(config, tep_size=2, num_gpus_per_node=8)
    args = _main_container(_component_by_type(result, "decode"))["args"]

    assert args[args.index("--tp") + 1] == "2"
    assert not any(
        arg == key or arg.startswith(f"{key}=")
        for arg in args
        for key in (
            "--attn-dp-size",
            "--attention-data-parallel-size",
            "--enable-dp-attention",
        )
    )
    assert (
        _main_container(_component_by_type(result, "decode"))["resources"]["limits"][
            "nvidia.com/gpu"
        ]
        == "2"
    )


def test_sglang_prefill_dp_limits_use_attn_dp_size() -> None:
    normalized = _normalize_prefill_dp_limits(
        ["--attn-dp-size", "2", "--max-running-requests", "1"]
    )

    assert normalized[normalized.index("--max-running-requests") + 1] == "2"
    assert normalized[normalized.index("--cuda-graph-bs-decode") + 1] == "2"


def test_sglang_dep_uses_attn_dp_size() -> None:
    """SGLang 1.0.0 rejects --enable-dp-attention; DEP sizes attention DP directly."""
    modifier = CONFIG_MODIFIERS["sglang"]
    config = modifier.load_default_config(mode="disagg")
    component = _component_by_type(config, "decode")
    _main_container(component)["args"] = [
        "--dp",
        "2",
        "--enable-dp-attention",
    ]

    result = modifier.set_config_dep_size(config, dep_size=4, num_gpus_per_node=8)
    args = _main_container(_component_by_type(result, "decode"))["args"]

    assert args[args.index("--tp") + 1] == "4"
    assert args[args.index("--attn-dp-size") + 1] == "4"
    assert args[args.index("--ep") + 1] == "4"
    assert "--dp" not in args
    assert "--enable-dp-attention" not in args


def test_sglang_set_prefill_config_uses_effective_mrr_override() -> None:
    """Later MRR overrides must drive CUDA graph batch-size safety."""
    modifier = CONFIG_MODIFIERS["sglang"]
    config = modifier.convert_config(
        modifier.load_default_config(mode="disagg"),
        target=EngineType.PREFILL,
    )
    component = _component_by_type(config, "decode")
    _main_container(component)["args"] = [
        "--max-running-requests=512",
        "--dp=2",
        "--enable-dp-attention",
    ]

    result = modifier.set_prefill_config(
        config,
        max_batch_size=1,
        max_num_tokens=5500,
    )
    args = _main_container(_component_by_type(result, "decode"))["args"]

    assert args.count("--max-running-requests") == 1
    assert args[args.index("--max-running-requests") + 1] == "2"
    assert args.count("--cuda-graph-bs-decode") == 1
    assert args[args.index("--cuda-graph-bs-decode") + 1] == "2"


def test_vllm_mamba_align_raises_max_num_batched_tokens() -> None:
    """vLLM Mamba align requires the scheduler token cap to cover block size."""
    modifier = CONFIG_MODIFIERS["vllm"]
    args = [
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--max-num-batched-tokens",
        "1024",
    ]

    with patch(
        "dynamo.profiler.utils.config_modifiers.vllm.get_mamba_cache_align_block_size",
        return_value=8320,
    ):
        result = modifier._apply_mamba_cache_align_token_floor(args, "nemotron")

    assert result[result.index("--max-num-batched-tokens") + 1] == "8320"


def test_vllm_mamba_align_normalizes_duplicate_token_caps() -> None:
    modifier = CONFIG_MODIFIERS["vllm"]
    args = [
        "--mamba-cache-mode",
        "align",
        "--max-num-batched-tokens",
        "20000",
        "--max-num-batched-tokens=1024",
    ]

    with patch(
        "dynamo.profiler.utils.config_modifiers.vllm.get_mamba_cache_align_block_size",
        return_value=8320,
    ):
        result = modifier._apply_mamba_cache_align_token_floor(args, "nemotron")

    assert result == [
        "--mamba-cache-mode",
        "align",
        "--max-num-batched-tokens",
        "8320",
    ]


def test_vllm_mamba_align_skips_without_explicit_align_mode() -> None:
    """Do not probe model metadata for ordinary prefix-caching decode workers."""
    modifier = CONFIG_MODIFIERS["vllm"]
    args = [
        "--enable-prefix-caching",
        "--max-num-batched-tokens",
        "1024",
    ]

    with patch(
        "dynamo.profiler.utils.config_modifiers.vllm.get_mamba_cache_align_block_size"
    ) as mock_floor:
        result = modifier._apply_mamba_cache_align_token_floor(args, "llama")

    mock_floor.assert_not_called()
    assert result == args


@pytest.mark.parametrize(
    "args, context_length, expected",
    [
        (["--max-model-len", "6500"], 2048, ["--max-model-len", "2048"]),
        (["--max-model-len=6500"], 4096, ["--max-model-len", "4096"]),
        (["--max-model-len", "6k"], 4096, ["--max-model-len", "4096"]),
        (["--max-model-len=6K"], 4096, ["--max-model-len", "4096"]),
        (["--max-model-len", "6.5k"], 4096, ["--max-model-len", "4096"]),
        (["--max-model-len", "2048"], 4096, ["--max-model-len", "2048"]),
        (
            ["--max-model-len", "2000", "--max-model-len=6500"],
            4096,
            ["--max-model-len", "4096"],
        ),
        (
            ["--max-model-len", "6500", "--max-model-len=2000"],
            4096,
            ["--max-model-len", "2000"],
        ),
        (
            ["--max-num-batched-tokens", "6012"],
            2048,
            ["--max-num-batched-tokens", "6012"],
        ),
    ],
)
def test_vllm_model_context_window_ceiling(
    args: list[str], context_length: int, expected: list[str]
) -> None:
    modifier = CONFIG_MODIFIERS["vllm"]

    with patch(
        "dynamo.profiler.utils.config_modifiers.vllm.get_model_context_length",
        return_value=context_length,
    ):
        result = modifier._apply_model_context_window_ceiling(args, "test/model")

    assert result == expected


def test_vllm_model_runtime_constraints_update_worker_configs() -> None:
    """Candidate-level vLLM postprocessing fixes generated worker args."""
    modifier = CONFIG_MODIFIERS["vllm"]
    config = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "test"},
        "spec": {
            "components": [
                _make_component("Frontend", "frontend"),
                _make_component(
                    "prefill",
                    "prefill",
                    args=[
                        "--max-model-len=6500",
                        "--mamba-cache-mode",
                        "align",
                        "--max-num-batched-tokens",
                        "1024",
                    ],
                ),
                _make_component(
                    "decode",
                    "decode",
                    args=[
                        "--max-model-len",
                        "6500",
                        "--mamba-cache-mode",
                        "align",
                        "--max-num-batched-tokens",
                        "1024",
                    ],
                ),
            ]
        },
    }

    with (
        patch(
            "dynamo.profiler.utils.config_modifiers.vllm.get_model_context_length",
            return_value=2048,
        ),
        patch(
            "dynamo.profiler.utils.config_modifiers.vllm.get_mamba_cache_align_block_size",
            return_value=8320,
        ),
    ):
        result = modifier.apply_model_runtime_constraints(config, "nemotron")

    components = _components_by_name(result)
    prefill_args = _main_container(components["prefill"])["args"]
    args = _main_container(components["decode"])["args"]
    assert prefill_args[prefill_args.index("--max-model-len") + 1] == "2048"
    assert prefill_args[prefill_args.index("--max-num-batched-tokens") + 1] == "8320"
    assert args[args.index("--max-model-len") + 1] == "2048"
    assert args[args.index("--max-num-batched-tokens") + 1] == "8320"


def test_vllm_model_runtime_constraints_skip_partial_decode_config() -> None:
    """Final DGD postprocessing should tolerate partial mocked configs."""
    modifier = CONFIG_MODIFIERS["vllm"]
    config = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "test"},
        "spec": {
            "components": [
                _make_component("Frontend", "frontend"),
                {
                    "name": "decode",
                    "type": "decode",
                    "podTemplate": {"spec": {"containers": []}},
                },
            ]
        },
    }

    result = modifier.apply_model_runtime_constraints(config, "nemotron")

    decode_component = _components_by_name(result)["decode"]
    assert decode_component["type"] == "decode"
    assert decode_component["podTemplate"]["spec"]["containers"] == []


def test_build_dgd_config_multinode_when_tp_exceeds_node() -> None:
    """Single instances that exceed node capacity still get multinode config."""
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="meta-llama/Llama-3-70B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.1.1",
        prefill_cli_args=["--max-running-requests", "1"],
        prefill_replicas=1,
        prefill_gpus=1,
        decode_cli_args=["--tp", "16"],
        decode_replicas=1,
        decode_gpus=16,
        num_gpus_per_node=8,
    )

    decode_component = _component_by_type(dgd_config, "decode")
    assert (
        _main_container(decode_component)["resources"]["limits"]["nvidia.com/gpu"]
        == "8"
    )
    assert decode_component["multinode"] == {"nodeCount": 2}


def test_build_dgd_config_multinode_parses_shell_joined_parallelism_args() -> None:
    """Multinode detection should handle shell-joined CLI args from templates."""
    modifier = CONFIG_MODIFIERS["sglang"]
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="meta-llama/Llama-3-70B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.1.1",
        prefill_cli_args=["--max-running-requests", "1"],
        prefill_replicas=1,
        prefill_gpus=1,
        decode_cli_args=["--tp 16", "--pp 2"],
        decode_replicas=1,
        decode_gpus=32,
        num_gpus_per_node=8,
    )

    decode_component = _component_by_type(dgd_config, "decode")
    assert (
        _main_container(decode_component)["resources"]["limits"]["nvidia.com/gpu"]
        == "8"
    )
    assert decode_component["multinode"] == {"nodeCount": 4}


# ---------------------------------------------------------------------------
# Orchestration-level test: each generated DGD receives the override once
# ---------------------------------------------------------------------------

_TOLERATION = {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}

# Base DGD returned by the mocked strategy — no tolerations yet.
_BASE_DGD = {
    "apiVersion": "nvidia.com/v1beta1",
    "kind": "DynamoGraphDeployment",
    "spec": {
        "components": [
            {
                "name": "decode",
                "type": "decode",
                "podTemplate": {
                    "spec": {
                        "containers": [
                            {
                                "name": "main",
                                "image": "my-image",
                                "args": ["--model", "m"],
                            }
                        ]
                    }
                },
                "replicas": 1,
            },
        ]
    },
}

# Legacy user override: toleration for a real service + one ghost service.
_OVERRIDE_DGD = {
    "spec": {
        "services": {
            "decode": {"extraPodSpec": {"tolerations": [_TOLERATION]}},
            "GhostService": {"extraPodSpec": {"tolerations": [_TOLERATION]}},
        }
    }
}


async def test_run_profile_applies_override_once_to_each_consumed_dgd(tmp_path) -> None:
    """Interpolation and final output each receive one independently merged DGD."""
    from dynamo.profiler.profile_sla import run_profile

    base_dgd = copy.deepcopy(_BASE_DGD)
    override_inputs: list[dict] = []

    def _fake_apply_dgd_overrides(dgd_config, overrides):
        override_inputs.append(copy.deepcopy(dgd_config))
        result = copy.deepcopy(dgd_config)
        components = _components_by_name(result)
        for name, service_override in overrides["spec"]["services"].items():
            if name not in components:
                continue
            pod_spec = _pod_spec(components[name])
            pod_spec["tolerations"] = service_override["extraPodSpec"]["tolerations"]
        _main_container(components["decode"])["args"].append("--override-applied")
        return result

    dgdr = DynamoGraphDeploymentRequestSpec(
        model="test/model",
        overrides=OverridesSpec(dgd=_OVERRIDE_DGD),
    )
    ops = ProfilerOperationalConfig(output_dir=str(tmp_path), dry_run=False)

    # Capture the disagg_config that run_interpolation receives.
    interpolation_kwargs: dict = {}

    async def _fake_interpolation(dgdr_arg, ops_arg, disagg_config, *args, **kwargs):
        interpolation_kwargs["disagg_config"] = copy.deepcopy(disagg_config)

    pick_result = {
        "dgd_config": base_dgd,
        "resolved_backend": "trtllm",
        "chosen_exp": "disagg",
        "best_config_df": None,
        "best_latencies": {"ttft": 0.0, "tpot": 0.0, "request_latency": 0.0},
    }

    with (
        patch("dynamo.profiler.profile_sla.valid_dgdr_spec"),
        patch("dynamo.profiler.profile_sla.validate_dgdr_dynamo_features"),
        patch(
            "dynamo.profiler.profile_sla.check_model_hardware_support",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.profile_sla._extract_profiler_params",
            return_value=(
                "test/model",
                "trtllm",
                "h100_sxm",
                8,
                4000,
                1000,
                None,
                2000.0,
                30.0,
                SearchStrategy.RAPID,
                "throughput",
            ),
        ),
        patch(
            "dynamo.profiler.profile_sla._execute_strategy",
            new=AsyncMock(
                return_value=(
                    pick_result,
                    PickedParallelConfig(),
                    PickedParallelConfig(),
                    2000.0,
                    30.0,
                )
            ),
        ),
        patch("dynamo.profiler.profile_sla.needs_profile_data", return_value=True),
        patch(
            "dynamo.profiler.profile_sla.run_interpolation",
            new=_fake_interpolation,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.apply_dgd_overrides",
            side_effect=_fake_apply_dgd_overrides,
        ),
        patch(
            "dynamo.profiler.profile_sla.assemble_final_config",
            return_value=copy.deepcopy(base_dgd),
        ) as assemble_final,
        patch(
            "dynamo.profiler.profile_sla._write_final_output", return_value=True
        ) as write_final,
        patch("dynamo.profiler.profile_sla.write_profiler_status"),
        patch(
            "dynamo.profiler.profile_sla.cleanup_remaining_deployments",
            new=AsyncMock(),
        ),
    ):
        await run_profile(dgdr, ops)

    assert interpolation_kwargs, "run_interpolation was never called"
    disagg_config = interpolation_kwargs["disagg_config"]

    # Tolerations and TRT-LLM runtime defaults must be present before interpolation.
    decode_component = _components_by_name(disagg_config)["decode"]
    pod_spec = _pod_spec(decode_component)
    assert pod_spec["tolerations"] == [_TOLERATION]

    # The main container must be preserved by the tolerations merge.
    main_container = _main_container(decode_component)
    assert main_container["image"] == "my-image"
    assert main_container["args"].count("--override-applied") == 1
    chunked_prefill_idx = main_container["args"].index(
        "--trtllm.enable_chunked_prefill"
    )
    assert main_container["args"][chunked_prefill_idx + 1] == "true"

    # GhostService (absent from base DGD) must be silently skipped.
    assert "GhostService" not in _components_by_name(disagg_config)

    # The final assembly receives the clean picked DGD, not the interpolation copy.
    assert assemble_final.call_args.args[2] == base_dgd
    assert len(override_inputs) == 2
    for override_input in override_inputs:
        args = _main_container(_components_by_name(override_input)["decode"])["args"]
        assert "--override-applied" not in args

    final_config = write_final.call_args.args[1]
    final_args = _main_container(_components_by_name(final_config)["decode"])["args"]
    assert final_args.count("--override-applied") == 1

    # Neither merge mutates the clean picked DGD.
    assert "tolerations" not in _pod_spec(_components_by_name(base_dgd)["decode"])


# ---------------------------------------------------------------------------
# Regression tests for #8568: pvc_name without pvcModelPath should NOT double
# the model path.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_build_dgd_config_pvc_without_model_path_uses_hf_model_name(
    backend,
) -> None:
    """When pvc_name is set but model_path is None (no pvcModelPath), workers
    must receive the HF model ID — not the mount path — and the PVC must still
    be mounted on all components.

    Regression test for https://github.com/ai-dynamo/dynamo/issues/8568
    """
    modifier = CONFIG_MODIFIERS[backend]
    pvc_name = "model-cache"
    pvc_mount_path = "/opt/model-cache"
    model_name = "Qwen/Qwen3-32B"

    dgd_config = modifier.build_dgd_config(
        mode="agg",
        model_name=model_name,
        image=f"nvcr.io/nvidia/ai-dynamo/{backend}-runtime:1.1.1",
        agg_cli_args=["--tp", "4"],
        agg_replicas=1,
        agg_gpus=4,
        pvc_name=pvc_name,
        pvc_mount_path=pvc_mount_path,
        # model_path is intentionally omitted (pvcModelPath not set)
    )

    # Workers must use HF model ID, NOT the mount path or a doubled path.
    for component in _worker_components(dgd_config):
        args = _main_container(component).get("args", [])
        flat_args = " ".join(args) if args else ""
        assert pvc_mount_path not in flat_args, (
            f"Worker '{component['name']}' model arg should be the HF model ID, "
            f"not the PVC mount path. args={args}"
        )

    # Every component must declare and mount the PVC.
    for component in dgd_config["spec"]["components"]:
        volumes = _pod_spec(component).get("volumes", [])
        assert any(
            volume.get("name") == pvc_name
            and volume.get("persistentVolumeClaim", {}).get("claimName") == pvc_name
            for volume in volumes
        )
        vms = _main_container(component).get("volumeMounts", [])
        mount_names = [vm["name"] for vm in vms if isinstance(vm, dict)]
        assert (
            pvc_name in mount_names
        ), f"Component '{component['name']}' is missing volumeMount for PVC '{pvc_name}'"


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_build_dgd_config_pvc_with_model_path_uses_pvc_path(backend) -> None:
    """When both pvc_name and model_path are set (pvcModelPath provided),
    workers must receive the full PVC path — not the HF model ID.

    Ensures the explicit-pvcModelPath path still works after the fix.
    """
    modifier = CONFIG_MODIFIERS[backend]
    pvc_name = "model-cache"
    pvc_mount_path = "/opt/model-cache"
    model_name = "Qwen/Qwen3-32B"
    model_path = "/opt/model-cache/snapshots/abc123"

    dgd_config = modifier.build_dgd_config(
        mode="agg",
        model_name=model_name,
        image=f"nvcr.io/nvidia/ai-dynamo/{backend}-runtime:1.1.1",
        agg_cli_args=["--tp", "4"],
        agg_replicas=1,
        agg_gpus=4,
        pvc_name=pvc_name,
        pvc_mount_path=pvc_mount_path,
        model_path=model_path,
    )

    # Workers must use the explicit PVC model path
    for component in _worker_components(dgd_config):
        args = _main_container(component).get("args", [])
        flat_args = " ".join(args) if args else ""
        assert (
            model_path in flat_args
        ), f"Worker '{component['name']}' should use PVC model path '{model_path}'. args={args}"
        assert args[args.index("--served-model-name") + 1] == model_name


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
def test_update_model_from_pvc_absolute_path_inside_mount_is_not_doubled(
    backend,
) -> None:
    """Absolute pvcModelPath values already under pvcMountPath are used as-is."""
    modifier = CONFIG_MODIFIERS[backend]
    pvc_name = "model-cache"
    pvc_mount_path = "/opt/models"
    model_name = "Qwen/Qwen3-32B"
    model_path = "/opt/models/hub/models--Qwen--Qwen3-32B/snapshots/abc123"
    dgd_config = modifier.build_dgd_config(
        mode="agg",
        model_name="stale/model",
        image=f"example/{backend}:test",
        agg_cli_args=[],
        agg_replicas=1,
        agg_gpus=1,
    )

    result = modifier.update_model_from_pvc(
        dgd_config,
        model_name=model_name,
        pvc_name=pvc_name,
        pvc_mount_path=pvc_mount_path,
        pvc_path=model_path,
    )

    for component in result["spec"]["components"]:
        args = _main_container(component).get("args", [])
        flat_args = " ".join(args) if args else ""
        assert f"{pvc_mount_path}{pvc_mount_path}" not in flat_args

    for component in _worker_components(result):
        args = _main_container(component).get("args", [])
        flat_args = " ".join(args) if args else ""
        assert model_path in flat_args


@pytest.mark.parametrize(
    "backend,model_arg",
    [("vllm", "--model"), ("sglang", "--model-path"), ("trtllm", "--model-path")],
)
def test_update_model_from_pvc_canonicalizes_duplicate_model_args(
    backend, model_arg
) -> None:
    """PVC model updates leave exactly one logical name and runtime path."""
    modifier = CONFIG_MODIFIERS[backend]
    model_name = "Qwen/Qwen3-32B"
    mount_path = "/opt/model-cache"
    model_path = f"{mount_path}/qwen3-32b"
    dgd_config = modifier.build_dgd_config(
        mode="agg",
        model_name="stale/model",
        image=f"example/{backend}:test",
        agg_cli_args=[],
        agg_replicas=1,
        agg_gpus=1,
    )

    worker_args = _main_container(_worker_components(dgd_config)[0])["args"]
    worker_args.extend(
        [
            f"{model_arg}=/stale/equal-form",
            model_arg,
            "/stale/split-form",
            "--served-model-name=stale-equal",
            "--served-model-name",
            "stale-split",
        ]
    )

    frontend_container = _main_container(_components_by_name(dgd_config)["Frontend"])
    frontend_container["args"] = frontend_container.get("args") or []
    frontend_args = frontend_container["args"]
    frontend_args.extend(
        [
            "--model-name=stale-equal",
            "--model-name",
            "stale-split",
            "--model-path=/stale/equal-form",
            "--model-path",
            "/stale/split-form",
        ]
    )

    result = modifier.update_model_from_pvc(
        dgd_config,
        model_name=model_name,
        pvc_name="model-cache",
        pvc_mount_path=mount_path,
        pvc_path="qwen3-32b",
    )

    result_worker_args = _main_container(_worker_components(result)[0])["args"]
    assert [
        arg
        for arg in result_worker_args
        if arg == model_arg or arg.startswith(f"{model_arg}=")
    ] == [model_arg]
    assert result_worker_args[result_worker_args.index(model_arg) + 1] == model_path
    assert [
        arg
        for arg in result_worker_args
        if arg == "--served-model-name" or arg.startswith("--served-model-name=")
    ] == ["--served-model-name"]
    assert (
        result_worker_args[result_worker_args.index("--served-model-name") + 1]
        == model_name
    )

    result_frontend_args = _main_container(_components_by_name(result)["Frontend"])[
        "args"
    ]
    assert [
        arg
        for arg in result_frontend_args
        if arg == "--model-name" or arg.startswith("--model-name=")
    ] == ["--model-name"]
    assert [
        arg
        for arg in result_frontend_args
        if arg == "--model-path" or arg.startswith("--model-path=")
    ] == ["--model-path"]
    assert (
        result_frontend_args[result_frontend_args.index("--model-name") + 1]
        == model_name
    )
    assert (
        result_frontend_args[result_frontend_args.index("--model-path") + 1]
        == model_path
    )


def test_build_dgd_config_pvc_without_model_path_sets_hf_home() -> None:
    """When pvc_name is set but model_path doesn't point inside the PVC,
    HF_HOME must be set to pvc_mount_path so HuggingFace finds cached weights."""
    modifier = CONFIG_MODIFIERS["sglang"]
    mount = "/opt/model-cache"
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="Qwen/Qwen3-32B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.1.0",
        prefill_cli_args=["--max-running-requests", "1"],
        prefill_replicas=1,
        prefill_gpus=1,
        decode_cli_args=["--tp", "4"],
        decode_replicas=1,
        decode_gpus=4,
        pvc_name="model-cache",
        pvc_mount_path=mount,
    )

    for component in dgd_config["spec"]["components"]:
        env_list = _main_container(component).get("env") or []
        hf_homes = [
            e for e in env_list if isinstance(e, dict) and e.get("name") == "HF_HOME"
        ]
        assert (
            len(hf_homes) == 1
        ), f"Expected exactly one HF_HOME env on {component['name']}, got {len(hf_homes)}"
        assert hf_homes[0]["value"] == mount


def test_build_dgd_config_pvc_with_model_path_no_hf_home() -> None:
    """When pvc_name is set and model_path points inside the PVC,
    HF_HOME should NOT be injected — model is loaded by explicit path."""
    modifier = CONFIG_MODIFIERS["sglang"]
    mount = "/opt/model-cache"
    dgd_config = modifier.build_dgd_config(
        mode="disagg",
        model_name="Qwen/Qwen3-32B",
        image="nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.1.0",
        prefill_cli_args=["--max-running-requests", "1"],
        prefill_replicas=1,
        prefill_gpus=1,
        decode_cli_args=["--tp", "4"],
        decode_replicas=1,
        decode_gpus=4,
        pvc_name="model-cache",
        pvc_mount_path=mount,
        model_path=f"{mount}/qwen3-32b",
    )

    for component in dgd_config["spec"]["components"]:
        env_list = _main_container(component).get("env") or []
        hf_homes = [
            e for e in env_list if isinstance(e, dict) and e.get("name") == "HF_HOME"
        ]
        assert (
            len(hf_homes) == 0
        ), f"HF_HOME should not be set on {component['name']} when model_path is a PVC subpath"


# -----------------------------------------------------------------------------
# auto_inject_trust_remote_code / model_has_auto_map
# -----------------------------------------------------------------------------


def _make_dgd_with_workers(*worker_names: str) -> dict:
    """Build a minimal v1beta1 DGD with workers and a Frontend."""
    components = [_make_component("Frontend", "frontend", args=["--http-port", "8000"])]
    for name in worker_names:
        component_type = (
            "prefill"
            if "prefill" in name.lower()
            else "decode"
            if "decode" in name.lower()
            else "worker"
        )
        components.append(
            _make_component(
                name,
                component_type,
                args=["--model", "some/model", "--tp", "1"],
            )
        )
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "test"},
        "spec": {"components": components},
    }


def test_model_has_auto_map_local_dir_with_auto_map(tmp_path) -> None:
    import json as _json

    from dynamo.profiler.utils.model_info import model_has_auto_map

    cfg = {
        "model_type": "nemotron_h",
        "auto_map": {
            "AutoConfig": "configuration_nemotron_h.NemotronHConfig",
            "AutoModelForCausalLM": "modeling_nemotron_h.NemotronHForCausalLM",
        },
    }
    (tmp_path / "config.json").write_text(_json.dumps(cfg))
    assert model_has_auto_map(tmp_path) is True


def test_model_has_auto_map_local_dir_without_auto_map(tmp_path) -> None:
    import json as _json

    from dynamo.profiler.utils.model_info import model_has_auto_map

    (tmp_path / "config.json").write_text(_json.dumps({"model_type": "llama"}))
    assert model_has_auto_map(tmp_path) is False


def test_model_has_auto_map_local_dir_missing_config_returns_false(tmp_path) -> None:
    from dynamo.profiler.utils.model_info import model_has_auto_map

    assert model_has_auto_map(tmp_path) is False


def test_materialize_dgd_injects_trust_remote_code_for_vllm() -> None:
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    components = _components_by_name(result)
    decode_args = _main_container(components["decode"])["args"]
    assert decode_args[-1] == "--trust-remote-code"
    # Original args preserved.
    assert decode_args[:-1] == ["--model", "some/model", "--tp", "1"]
    # Frontend untouched.
    assert "--trust-remote-code" not in _main_container(components["Frontend"])["args"]


def test_materialize_dgd_injects_trust_remote_code_for_sglang() -> None:
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("SglangDecodeWorker", "SglangPrefillWorker")
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="sglang",
            model_name_or_path="some/model",
        )

    components = _components_by_name(result)
    for component_name in ("SglangDecodeWorker", "SglangPrefillWorker"):
        args = _main_container(components[component_name])["args"]
        assert args.count("--trust-remote-code") == 1


def test_materialize_dgd_skips_trust_when_no_auto_map() -> None:
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    with patch(
        "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
        return_value=False,
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    args = _main_container(_components_by_name(result)["decode"])["args"]
    assert "--trust-remote-code" not in args


def test_materialize_dgd_fails_closed_for_mutable_remote_ref() -> None:
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=False,
        ),
    ):
        with pytest.raises(
            RuntimeError, match="Refusing to auto-inject --trust-remote-code"
        ):
            materialize_dgd(
                cfg,
                purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
                runtime_backend="vllm",
                model_name_or_path="some/model",
            )


def test_materialize_dgd_skips_trust_for_trtllm() -> None:
    """TRT-LLM uses a YAML field, not the CLI flag."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("TRTLLMDecodeWorker")
    with patch(
        "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
        return_value=True,
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="trtllm",
            model_name_or_path="some/model",
        )

    args = _main_container(_components_by_name(result)["TRTLLMDecodeWorker"])["args"]
    assert "--trust-remote-code" not in args


def test_materialize_dgd_remote_ref_with_explicit_override_skips_error() -> None:
    """When the user already set --trust-remote-code via overrides, the
    mutable-remote-ref error must not fire — the manual escape hatch works."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    # Simulate user override having already appended the flag.
    _main_container(_components_by_name(cfg)["decode"])["args"].append(
        "--trust-remote-code"
    )

    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=False,
        ),
    ):
        # Should NOT raise RuntimeError because the flag is already present.
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/remote-model",
        )

    args = _main_container(_components_by_name(result)["decode"])["args"]
    assert args.count("--trust-remote-code") == 1


def test_materialize_dgd_trust_injection_is_idempotent() -> None:
    """Running materialize_dgd twice must not duplicate the flag."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )
        result2 = materialize_dgd(
            result,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    args = _main_container(_components_by_name(result2)["decode"])["args"]
    assert args.count("--trust-remote-code") == 1


def test_materialize_dgd_respects_existing_trust_flag() -> None:
    """An explicit --trust-remote-code already in args must not be duplicated."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    _main_container(_components_by_name(cfg)["decode"])["args"].append(
        "--trust-remote-code"
    )

    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    args = _main_container(_components_by_name(result)["decode"])["args"]
    assert args.count("--trust-remote-code") == 1


def test_materialize_dgd_excludes_frontend_and_planner() -> None:
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = _make_dgd_with_workers("decode")
    cfg["spec"]["components"].append(
        _make_component("Planner", "planner", args=["--interval", "30"])
    )
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    components = _components_by_name(result)
    assert "--trust-remote-code" not in _main_container(components["Frontend"])["args"]
    assert "--trust-remote-code" not in _main_container(components["Planner"])["args"]


def test_materialize_dgd_shell_form_worker() -> None:
    """Shell-form workers (command=['sh','-c'], args=['<single string>']) must
    have the flag appended inside the string, not as a second list element."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    cfg = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "test"},
        "spec": {
            "components": [
                _make_component(
                    "decode",
                    "decode",
                    command=["sh", "-c"],
                    args=[
                        "python3 -m vllm.entrypoints.openai.api_server "
                        "--model some/model --tp 1"
                    ],
                )
            ]
        },
    }
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    result_args = _main_container(_components_by_name(result)["decode"])["args"]
    # Must still be a single-element list (shell form preserved).
    assert isinstance(result_args, list) and len(result_args) == 1
    assert result_args[0].endswith("--trust-remote-code")

    # Idempotency: materializing again must not duplicate the flag.
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result2 = materialize_dgd(
            result,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    result2_args = _main_container(_components_by_name(result2)["decode"])["args"]
    assert len(result2_args) == 1
    assert result2_args[0].count("--trust-remote-code") == 1


def test_materialize_dgd_shell_form_preserves_syntax() -> None:
    """Shell-form args with shell operators (&&, |, etc.) must not be
    corrupted by shlex round-tripping."""
    from dynamo.profiler.utils.dgd_materialization import (
        DGDMaterializationPurpose,
        materialize_dgd,
    )

    original_cmd = (
        "export FOO=bar && python3 -m vllm.entrypoints.openai.api_server "
        "--model some/model --tp 1"
    )
    cfg = {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "test"},
        "spec": {
            "components": [
                _make_component(
                    "decode",
                    "decode",
                    command=["sh", "-c"],
                    args=[original_cmd],
                )
            ]
        },
    }
    with (
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_has_auto_map",
            return_value=True,
        ),
        patch(
            "dynamo.profiler.utils.dgd_materialization.model_ref_allows_implicit_trust_remote_code",
            return_value=True,
        ),
    ):
        result = materialize_dgd(
            cfg,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path="some/model",
        )

    result_args = _main_container(_components_by_name(result)["decode"])["args"]
    assert len(result_args) == 1
    # The original shell syntax (&&, export) must be preserved verbatim.
    assert result_args[0] == original_cmd + " --trust-remote-code"


@pytest.mark.parametrize(
    ("path_kind", "expected"),
    [
        ("directory", True),
        ("symlink", True),
        ("file", False),
        ("missing", False),
        ("child_of_file", False),
    ],
)
def test_implicit_trust_requires_local_directory(tmp_path, path_kind, expected):
    model_path = tmp_path / "model"
    if path_kind == "directory":
        model_path.mkdir()
    elif path_kind == "symlink":
        target = tmp_path / "snapshot"
        target.mkdir()
        model_path.symlink_to(target, target_is_directory=True)
    elif path_kind in ("file", "child_of_file"):
        model_path.touch()
        if path_kind == "child_of_file":
            model_path /= "child"

    assert model_ref_allows_implicit_trust_remote_code(model_path) is expected


@pytest.mark.parametrize("explicit_trust", [False, True])
def test_materialize_dgd_inaccessible_model_path(
    tmp_path, monkeypatch, caplog, explicit_trust
):
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text("{}")
    error = PermissionError(errno.EACCES, "Cannot inspect model", str(model_path))
    original_stat = Path.stat

    def stat(self, *args, **kwargs):
        if self == model_path:
            raise error
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    config = _make_dgd_with_workers("decode")
    if explicit_trust:
        _main_container(_components_by_name(config)["decode"])["args"].append(
            "--trust-remote-code"
        )
    original_config = copy.deepcopy(config)

    if explicit_trust:
        result = materialize_dgd(
            config,
            purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
            runtime_backend="vllm",
            model_name_or_path=str(model_path),
        )
        assert result == original_config
    else:
        with pytest.raises(RuntimeError, match="Cannot inspect model path") as exc:
            materialize_dgd(
                config,
                purpose=DGDMaterializationPurpose.FINAL_OUTPUT,
                runtime_backend="vllm",
                model_name_or_path=str(model_path),
            )
        assert exc.value.__cause__ is error
        assert str(model_path) in str(exc.value)
        assert "symlink ownership" in str(exc.value)
        assert "modelCache.pvcModelPath" in str(exc.value)
        assert "mutable remote" not in str(exc.value)

    assert config == original_config
    assert "auto_map detection is inconclusive" in caplog.text
    assert "injecting --trust-remote-code" not in caplog.text


def test_model_has_auto_map_returns_true_on_unexpected_error() -> None:
    """Unexpected errors (network, auth) must return True (conservative default)
    rather than silently returning False and risking a missed injection."""
    from dynamo.profiler.utils.model_info import model_has_auto_map

    with patch(
        "dynamo.profiler.utils.model_info.hf_hub_download",
        side_effect=OSError("simulated network failure"),
    ):
        result = model_has_auto_map("some/hf-model")

    assert result is True


def test_model_has_auto_map_returns_false_for_repo_not_found() -> None:
    """RepositoryNotFoundError means the model doesn't exist — no custom code.
    The detection uses type(e).__name__ so no huggingface_hub import is needed."""
    from dynamo.profiler.utils.model_info import model_has_auto_map

    class RepositoryNotFoundError(Exception):
        pass

    with patch(
        "dynamo.profiler.utils.model_info.hf_hub_download",
        side_effect=RepositoryNotFoundError("404"),
    ):
        result = model_has_auto_map("nonexistent/model")

    assert result is False


def test_model_has_auto_map_returns_false_for_malformed_json(tmp_path) -> None:
    """Malformed config.json must return False (can't parse, assume no auto_map)."""
    from dynamo.profiler.utils.model_info import model_has_auto_map

    (tmp_path / "config.json").write_text("{this is not valid json}")
    result = model_has_auto_map(tmp_path)
    assert result is False
