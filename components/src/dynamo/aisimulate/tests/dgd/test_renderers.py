# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import functools
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from aisim.generator.request.schema import ModelFacts
from aisim.sweeper.config import Workload

from dynamo.aisimulate.output.dgd.renderers import (
    CandidateMaterializationError,
    DGDGenerationOptions,
)
from dynamo.aisimulate.output.dgd.renderers import base as base_module
from dynamo.aisimulate.output.dgd.renderers import render_dgd
from dynamo.aisimulate.output.dgd.renderers.aic import renderer as aic_renderer
from dynamo.frontend.frontend_args import FrontendArgGroup, FrontendConfig
from dynamo.profiler.utils.config_modifiers import vllm

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.planner,
    pytest.mark.parallel,
]


@pytest.mark.timeout(60)
def test_renderer_contract_import_does_not_load_runtime_modifiers() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import dynamo.aisimulate.output.dgd.renderers.base; "
                "assert 'dynamo.profiler.utils.dgd_materialization' not in sys.modules; "
                "assert 'dynamo.planner' not in sys.modules"
            ),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr


def _candidate(**overrides):
    config = {
        "backend": "vllm",
        "backend_version": "0.20.1",
    }
    config.update(overrides)
    return SimpleNamespace(config=config)


def _options(**overrides) -> DGDGenerationOptions:
    values = {
        "runtime_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0",
        "namespace": "demo",
        "num_gpus_per_node": 8,
    }
    values.update(overrides)
    return DGDGenerationOptions(**values)


def _runtime(version: str) -> dict[str, str]:
    return {"runtime_image": f"nvcr.io/nvidia/ai-dynamo/vllm-runtime:{version}"}


def _stub_dgd_finalization(monkeypatch) -> None:
    monkeypatch.setattr(base_module, "_materialize_dgd", lambda dgd, **_kwargs: dgd)


def _frontend_router_env(router_config: dict, **options) -> dict[str, str]:
    """Return the frontend env that a router Candidate exports to one runtime."""
    patched = base_module.patch_dgd_manifest(
        """
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components:
  - name: Frontend
    type: frontend
    podTemplate:
      spec:
        containers:
        - name: main
          args: []
""",
        _candidate(adapters={"dynamo.router": router_config}),
        _options(**options),
        dgd_name="sweeper-dgd",
    )
    frontend = yaml.safe_load(patched)["spec"]["components"][0]
    return {
        item["name"]: item["value"]
        for item in frontend["podTemplate"]["spec"]["containers"][0]["env"]
    }


@dataclass(frozen=True)
class _SweeperCandidate:
    config: dict
    used_gpus: int


def _disagg_candidate(backend: str, backend_version: str) -> _SweeperCandidate:
    roles = {
        f"{role}_{field}": value
        for role in ("prefill", "decode")
        for field, value in {
            "tp": 1,
            "pp": 1,
            "attention_dp": 1,
            "moe_tp": 1,
            "moe_ep": 1,
            "strategy": "tp",
            "replicas": 1,
            "max_num_batched_tokens": 4096,
            "max_num_seqs": 64,
            "block_size": 32,
            "gpu_memory_utilization": 0.9,
            "enable_prefix_caching": role == "prefill",
        }.items()
    }
    return _SweeperCandidate(
        config={
            "deployment_mode": "disagg",
            "backend": backend,
            "backend_version": backend_version,
            "model_name": "Qwen/Qwen3-32B",
            "hardware_sku": "h200_sxm",
            **roles,
        },
        used_gpus=2,
    )


def _transfer_buffer_args(rendered: str) -> dict[str, dict[str, str]]:
    """Map each disaggregated role to its ``cache_transceiver_config`` flags."""
    flags = {}
    for component in yaml.safe_load(rendered)["spec"]["components"]:
        if component.get("type") not in {"prefill", "decode"}:
            continue
        args = next(
            container
            for container in component["podTemplate"]["spec"]["containers"]
            if container.get("name") == "main"
        )["args"]
        flags[component["type"]] = {
            name: value
            for name, value in pairwise(args)
            if name.startswith("--trtllm.cache_transceiver_config.")
        }
    return flags


def _without_transfer_buffer_size(rendered: str) -> dict:
    buffer_arg = "--trtllm.cache_transceiver_config.max_tokens_in_buffer"
    dgd = yaml.safe_load(rendered)
    for component in dgd["spec"]["components"]:
        for container in (
            component.get("podTemplate", {}).get("spec", {}).get("containers", [])
        ):
            args = container.get("args") or []
            if buffer_arg in args:
                start = args.index(buffer_arg)
                del args[start : start + 2]
    return dgd


@pytest.mark.parametrize(
    ("backend", "backend_version", "image"),
    [
        ("trtllm", "1.3.0rc23", "tensorrtllm-runtime"),
        ("vllm", "0.20.1", "vllm-runtime"),
        ("sglang", "0.5.9", "sglang-runtime"),
    ],
)
def test_installed_aic_renders_trace_workloads_like_synthetic_ones(
    monkeypatch, tmp_path, backend, backend_version, image
) -> None:
    # Keep the renders offline: model facts come from the request below.
    monkeypatch.setattr(vllm, "get_model_context_length", lambda _model: None)
    monkeypatch.setattr(vllm, "get_mamba_cache_align_block_size", lambda _model: None)
    from_candidate, generate = aic_renderer._load_generator_api()
    monkeypatch.setattr(
        aic_renderer,
        "_load_generator_api",
        lambda: (
            functools.partial(
                from_candidate,
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            ),
            generate,
        ),
    )
    _stub_dgd_finalization(monkeypatch)
    trace = tmp_path / "window.jsonl"
    trace.write_text("{}\n")
    candidate = _disagg_candidate(backend, backend_version)
    options = _options(runtime_image=f"nvcr.io/nvidia/ai-dynamo/{image}:1.5.0")

    def render(workload) -> str:
        return render_dgd(candidate, workload, options, dgd_name="sweeper-dgd")

    traced = render(
        Workload(trace_path=str(trace), trace_paths=[str(trace)], trace_format="dynamo")
    )
    synthetic = render({"isl": 4000, "osl": 1000})

    # AIC derives only TensorRT-LLM's transfer buffer size from request
    # lengths, so a trace DGD is the synthetic one without that size.
    assert yaml.safe_load(traced) == _without_transfer_buffer_size(synthetic)
    if backend == "trtllm":
        # The trace keeps the transceiver backend; TensorRT-LLM sizes the buffer.
        assert _transfer_buffer_args(traced) == {
            role: {"--trtllm.cache_transceiver_config.backend": "DEFAULT"}
            for role in ("prefill", "decode")
        }
        assert all(
            "--trtllm.cache_transceiver_config.max_tokens_in_buffer" in flags
            for flags in _transfer_buffer_args(synthetic).values()
        )


def test_direct_renderer_preserves_evaluation_context() -> None:
    candidate = _disagg_candidate("vllm", "0.20.1")
    candidate.config["model_name"] = str(
        Path(__file__).resolve().parent / "e2e/fixtures/tiny-model"
    )
    candidate.config["concurrency"] = 64
    rendered = render_dgd(
        candidate,
        SimpleNamespace(isl=4000, osl=1000),
        _options(),
        dgd_name="sweeper-dgd",
        renderer="direct",
    )

    dgd = yaml.safe_load(rendered)
    metadata = dgd["metadata"]
    evaluation_context = metadata.pop("annotations")[
        "nvidia.com/sweeper-evaluation-context"
    ]
    assert json.loads(evaluation_context) == {
        "concurrency": 64,
        "hardware_sku": "h200_sxm",
    }
    assert metadata == {
        "name": "sweeper-dgd",
        "namespace": "demo",
    }
    assert "runtimeVersionOverride" not in dgd["spec"]["components"][0]


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        (_candidate(backend="unknown"), "candidate backend must be one of"),
        (_candidate(backend_version=""), "candidate backend_version must be"),
    ],
)
def test_materialize_requires_renderer_candidate_fields(candidate, message) -> None:
    with pytest.raises(CandidateMaterializationError, match=message):
        render_dgd(
            candidate,
            SimpleNamespace(isl=4000, osl=1000),
            _options(),
            dgd_name="sweeper-dgd",
        )


def test_patch_manifest_preserves_non_dgd_documents(monkeypatch) -> None:
    _stub_dgd_finalization(monkeypatch)
    rendered = """
apiVersion: v1
kind: ConfigMap
metadata:
  name: engine-config
data:
  engine.yaml: preserved
---
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components: []
"""

    patched = base_module.patch_dgd_manifest(
        rendered,
        _candidate(),
        _options(),
        dgd_name="sweeper-dgd",
    )

    documents = list(yaml.safe_load_all(patched))
    assert [document["kind"] for document in documents] == [
        "ConfigMap",
        "DynamoGraphDeployment",
    ]
    assert documents[0] == {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "engine-config"},
        "data": {"engine.yaml": "preserved"},
    }
    assert documents[1]["metadata"]["name"] == "sweeper-dgd"


def test_patch_manifest_applies_shared_legacy_finalization(monkeypatch) -> None:
    calls = []

    def fake_materialize(dgd, *, purpose, runtime_backend, model_name_or_path):
        calls.append((purpose, runtime_backend, model_name_or_path))
        return dgd

    monkeypatch.setattr(base_module, "_materialize_dgd", fake_materialize)

    patched = base_module.patch_dgd_manifest(
        """
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components:
  - name: TRTLLMWorker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          args: []
""",
        _candidate(backend="trtllm", model_name="Qwen/Qwen3-32B"),
        _options(),
        dgd_name="sweeper-dgd",
    )

    dgd = yaml.safe_load(patched)
    args = dgd["spec"]["components"][0]["podTemplate"]["spec"]["containers"][0]["args"]
    index = args.index("--trtllm.enable_chunked_prefill")
    assert args[index + 1] == "true"
    assert len(calls) == 1
    assert calls[0][0].value == "final output"
    assert calls[0][1:] == ("trtllm", "Qwen/Qwen3-32B")


def test_patch_manifest_router_configuration_round_trips_through_frontend(
    monkeypatch,
) -> None:
    _stub_dgd_finalization(monkeypatch)
    candidate = _candidate(
        adapters={
            "dynamo.router": {
                "policy": "kv_router",
                "prefill_load_model": {"type": "none"},
                "cache_threshold": 0.7,
                "balance_abs_threshold": 16.0,
                "balance_rel_threshold": 1.5,
            }
        }
    )

    patched = base_module.patch_dgd_manifest(
        """
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components:
  - name: Frontend
    type: frontend
    podTemplate:
      spec:
        containers:
        - name: main
          args: []
""",
        candidate,
        _options(**_runtime("1.9.0")),
        dgd_name="sweeper-dgd",
    )

    frontend = yaml.safe_load(patched)["spec"]["components"][0]
    env = {
        item["name"]: item["value"]
        for item in frontend["podTemplate"]["spec"]["containers"][0]["env"]
    }
    assert env == {
        "DYN_ROUTER_MODE": "kv",
        "DYN_ROUTER_CACHE_THRESHOLD": "0.7",
        "DYN_ROUTER_BALANCE_ABS_THRESHOLD": "16.0",
        "DYN_ROUTER_BALANCE_REL_THRESHOLD": "1.5",
        "DYN_ROUTER_PREFILL_LOAD_MODEL": "none",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    parser = argparse.ArgumentParser()
    FrontendArgGroup().add_arguments(parser)
    config = FrontendConfig.from_cli_args(parser.parse_args([]))
    config.validate()

    assert config.router_mode == "kv"
    assert config.cache_threshold == 0.7
    assert config.balance_abs_threshold == 16
    assert config.balance_rel_threshold == 1.5
    assert config.router_prefill_load_model == "none"


@pytest.mark.parametrize(
    ("router_config", "expected_temperature"),
    [
        ({"mode": "kv_router", "router_temperature": 0.7}, "0.7"),
        (
            {
                "mode": "kv_router",
                "router_temperature": 0.7,
                "temperature": 0.2,
            },
            "0.2",
        ),
    ],
)
def test_patch_manifest_preserves_native_router_temperature(
    monkeypatch, router_config, expected_temperature
) -> None:
    _stub_dgd_finalization(monkeypatch)

    patched = base_module.patch_dgd_manifest(
        """
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components:
  - name: Frontend
    type: frontend
    podTemplate:
      spec:
        containers:
        - name: main
          args: []
""",
        _candidate(adapters={"dynamo.router": router_config}),
        _options(**_runtime("1.9.0")),
        dgd_name="sweeper-dgd",
    )

    frontend = yaml.safe_load(patched)["spec"]["components"][0]
    env = {
        item["name"]: item["value"]
        for item in frontend["podTemplate"]["spec"]["containers"][0]["env"]
    }
    assert env["DYN_ROUTER_WORKER_SELECTION_POLICY"] == "dynamo-linear-cost-fn"
    assert env["DYN_ROUTER_TEMPERATURE"] == expected_temperature


def test_router_export_rejects_mixed_cost_models():
    candidate = _candidate(
        adapters={
            "dynamo.router": {
                "policy": "kv_router",
                "temperature": 0.0,
                "cache_threshold": 0.5,
            }
        }
    )
    with pytest.raises(
        CandidateMaterializationError, match="mixes linear and two-tier"
    ):
        base_module._apply_router_config({}, candidate, _options())


_PINNED_LINEAR = {"DYN_ROUTER_WORKER_SELECTION_POLICY": "dynamo-linear-cost-fn"}


@pytest.mark.parametrize(
    ("runtime", "pinned_policy"),
    [
        # Additive scoring is the default before 1.9.0, and those frontends do
        # not register dynamo-linear-cost-fn.
        (_runtime("1.5.0"), {}),
        (_runtime("1.8.12"), {}),
        (_runtime("1.9.0"), _PINNED_LINEAR),
        (_runtime("1.10.0"), _PINNED_LINEAR),
        (
            {
                "runtime_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0",
                "runtime_version_override": "1.9.0",
            },
            _PINNED_LINEAR,
        ),
    ],
    ids=["1.5.0", "1.8.12", "1.9.0", "1.10.0", "override-1.9.0"],
)
def test_additive_router_candidate_pins_linear_only_on_a_two_tier_runtime(
    monkeypatch, runtime, pinned_policy
) -> None:
    _stub_dgd_finalization(monkeypatch)

    env = _frontend_router_env(
        {
            "policy": "kv_router",
            "prefill_load_model": {"type": "none"},
            "overlap_score_credit": 0.5,
            "prefill_load_scale": 0.25,
            "temperature": 0.2,
        },
        **runtime,
    )

    assert env == {
        "DYN_ROUTER_MODE": "kv",
        "DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT": "0.5",
        "DYN_ROUTER_PREFILL_LOAD_SCALE": "0.25",
        "DYN_ROUTER_TEMPERATURE": "0.2",
        "DYN_ROUTER_PREFILL_LOAD_MODEL": "none",
        **pinned_policy,
    }


@pytest.mark.parametrize("runtime_version", ["1.5.0", "1.8.12"])
def test_two_tier_router_candidate_needs_a_two_tier_runtime(
    monkeypatch, runtime_version
) -> None:
    _stub_dgd_finalization(monkeypatch)

    with pytest.raises(
        CandidateMaterializationError,
        match=re.escape(
            "two-tier router thresholds need a Dynamo 1.9.0 or later runtime, "
            f"got runtime version {runtime_version}"
        )
        + "$",
    ):
        _frontend_router_env(
            {"policy": "kv_router", "balance_abs_threshold": 16.0},
            **_runtime(runtime_version),
        )


@pytest.mark.parametrize("runtime_version", ["1.5.0", "1.9.0"])
def test_kv_router_candidate_without_cost_parameters_exports_on_any_runtime(
    monkeypatch, runtime_version
) -> None:
    _stub_dgd_finalization(monkeypatch)

    env = _frontend_router_env({"policy": "kv_router"}, **_runtime(runtime_version))

    assert env == {"DYN_ROUTER_MODE": "kv", "DYN_ROUTER_PREFILL_LOAD_MODEL": "none"}


def test_patch_manifest_rejects_router_runtime_model_without_configuration(
    monkeypatch,
) -> None:
    _stub_dgd_finalization(monkeypatch)
    candidate = _candidate(
        adapters={
            "dynamo.router": {
                "policy": "kv_router",
                "prefill_load_model": {"type": "ais"},
            }
        }
    )

    with pytest.raises(CandidateMaterializationError, match="runtime model"):
        base_module.patch_dgd_manifest(
            """
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components:
  - name: Frontend
    type: frontend
    podTemplate:
      spec:
        containers:
        - name: main
          args: []
""",
            candidate,
            _options(),
            dgd_name="sweeper-dgd",
        )


def test_patch_manifest_preserves_candidate_context_length(monkeypatch) -> None:
    _stub_dgd_finalization(monkeypatch)

    patched = base_module.patch_dgd_manifest(
        """
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: generated
spec:
  components:
  - name: VllmWorker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          args: [--max-model-len, "40960"]
""",
        _candidate(context_length=8192),
        _options(),
        dgd_name="sweeper-dgd",
    )

    worker = yaml.safe_load(patched)["spec"]["components"][0]
    args = worker["podTemplate"]["spec"]["containers"][0]["args"]
    assert args.count("--max-model-len") == 1
    assert args[args.index("--max-model-len") + 1] == "8192"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("runtime_image", "", "runtime_image must not be empty"),
        ("num_gpus_per_node", 0, "num_gpus_per_node must be positive"),
        (
            "runtime_version_override",
            "1.5",
            "runtime_version_override must be a canonical",
        ),
    ],
)
def test_generation_options_validate_inputs(
    field: str, value: object, message: str
) -> None:
    values = {
        "runtime_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0",
        "num_gpus_per_node": 8,
    }
    values[field] = value
    with pytest.raises(ValueError, match=message):
        DGDGenerationOptions(**values)


def test_generation_options_require_semver_image_without_override() -> None:
    with pytest.raises(ValueError, match="runtime_image must have a canonical"):
        DGDGenerationOptions(
            runtime_image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:latest",
            num_gpus_per_node=8,
        )
