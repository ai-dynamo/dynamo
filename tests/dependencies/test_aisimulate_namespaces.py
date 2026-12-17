# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify Dynamo consumes the canonical AISimulate wheel and namespaces."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import textwrap
import tomllib
from collections.abc import Iterator
from importlib import metadata, resources
from pathlib import Path
from types import ModuleType

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.aiconfigurator,
]

ROOT = Path(__file__).resolve().parents[2]
LEGACY_DISTRIBUTIONS = {
    "aiconfigurator",
    "aiconfigurator-core",
    # Installed next to aisim, the former distribution breaks the import.
    "aisimulate",
    "aisimulate-core",
}
CARGO_LOCKFILES = (
    ROOT / "Cargo.lock",
    ROOT / "lib/bindings/python/Cargo.lock",
)
DYNAMO_SOURCES = ROOT / "components/src/dynamo"
AIC_COPY = DYNAMO_SOURCES / "profiler/aic"
# AISimulate is removing these; the profiler carries its own copy of what it used.
RETIRED_MODULES = (
    "aiconfigurator",
    "aiconfigurator_core",
    "aisim.generator.enumerate",
    "aisim.generator.module_bridge",
    "aisim.legacy_cli",
    "aisim.sdk",
)


@pytest.mark.timeout(30)
def test_operator_schemas_do_not_load_aisimulate_runtime() -> None:
    script = textwrap.dedent(
        """
        import importlib.abc
        import runpy
        import sys

        class WithoutAIS(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'aisim', 'aisim_core'}:
                    raise ModuleNotFoundError('AIS runtime is unavailable', name=fullname)

        sys.meta_path.insert(0, WithoutAIS())
        # Run as '__main__' the file ends in sys.exit() and the cases below never run.
        namespace = runpy.run_path(sys.argv[1])
        assert namespace['main']() == 0
        try:
            namespace['PlannerConfig'](
                mode='decode',
                ais_perf_model={'roles': {'decode': {
                    'model': 'model', 'system': 'system', 'backend': 'vllm',
                }}},
            )
        except ModuleNotFoundError as error:
            assert error.name == 'aisim_core'
        else:
            raise AssertionError('Explicit AIS configuration requires its runtime')
        try:
            namespace['PlannerConfig'](
                mode='decode',
                ais_perf_model={
                    'dataset_profiles': {'decode': {
                        'root': '/dataset', 'manifest': 'profile.json',
                    }},
                    'model': 'model',
                },
            )
        except namespace['pydantic'].ValidationError as error:
            assert 'ais_perf_model.model' in str(error)
            assert 'Extra inputs are not permitted' in str(error)
        else:
            raise AssertionError('A key next to dataset_profiles is rejected')
        try:
            namespace['PlannerConfig'](
                mode='decode',
                ais_perf_model={
                    'model': 'Qwen/Qwen3-32B', 'system': 'system', 'backend': 'vllm',
                },
            )
        except ModuleNotFoundError as error:
            assert error.name == 'aisim_core'
        else:
            raise AssertionError('A perf model config requires the AIS runtime')
        """
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(ROOT / "deploy/operator/api/scripts/validate_pydantic_models.py"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _requirement_names(requirements: list[str]) -> set[str]:
    return {canonicalize_name(Requirement(item).name) for item in requirements}


def _requirements_file_names(path: Path) -> set[str]:
    requirements = [
        line.split("#", 1)[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    ]
    return _requirement_names(requirements)


def test_no_manifest_installs_retired_aic_distributions() -> None:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        root_project = tomllib.load(handle)["project"]
    with (ROOT / "benchmarks/pyproject.toml").open("rb") as handle:
        benchmark_project = tomllib.load(handle)["project"]
    with (ROOT / "lib/bindings/python/Cargo.toml").open("rb") as handle:
        bindings_cargo = tomllib.load(handle)
    requirement_sets = [
        (
            "pyproject.toml project.dependencies",
            _requirement_names(root_project["dependencies"]),
        ),
        *(
            (
                f"pyproject.toml project.optional-dependencies.{name}",
                _requirement_names(requirements),
            )
            for name, requirements in root_project["optional-dependencies"].items()
        ),
        (
            "benchmarks/pyproject.toml project.dependencies",
            _requirement_names(benchmark_project["dependencies"]),
        ),
        (
            "container/deps/requirements.frontend.txt",
            _requirements_file_names(ROOT / "container/deps/requirements.frontend.txt"),
        ),
        (
            "container/deps/requirements.planner.txt",
            _requirements_file_names(ROOT / "container/deps/requirements.planner.txt"),
        ),
    ]
    for label, names in requirement_sets:
        retired = names & LEGACY_DISTRIBUTIONS
        assert not retired, f"{label} installs retired distributions: {sorted(retired)}"

    features = bindings_cargo["features"]
    dependencies = bindings_cargo["dependencies"]
    assert "aiconfigurator-core" not in dependencies
    for lockfile in CARGO_LOCKFILES:
        with lockfile.open("rb") as handle:
            packages = tomllib.load(handle)["package"]
        assert all(package["name"] != "aiconfigurator-core" for package in packages)
    assert features["ais-forward-pass"] == ["dep:aisim-core"]
    assert "aic-forward-pass" not in features
    with (ROOT / "Cargo.toml").open("rb") as handle:
        canonical_core = tomllib.load(handle)["workspace"]["dependencies"]["aisim-core"]
    assert dependencies["aisim-core"] == {
        **canonical_core,
        "optional": True,
        "features": ["python"],
    }
    requirement = next(
        Requirement(item)
        for item in root_project["dependencies"]
        if canonicalize_name(Requirement(item).name) == "aisim"
    )
    if "git" in canonical_core:
        assert requirement.url == (
            f"git+{canonical_core['git']}@{canonical_core['rev']}"
            "#subdirectory=python/aisimulate"
        )
    else:
        assert Version(str(requirement.specifier).removeprefix("==")) == Version(
            canonical_core["version"].removeprefix("=")
        )


def test_aisimulate_wheel_uses_canonical_import_namespaces() -> None:
    if sys.version_info < (3, 11) or sys.version_info >= (3, 14):
        pytest.skip("AISimulate supports Python 3.11 through 3.13")

    release = metadata.distribution("aisim")
    release_requirements = _requirement_names(release.requires or [])
    release_files = {str(path) for path in release.files or []}

    assert not (release_requirements & LEGACY_DISTRIBUTIONS)
    assert "aisim/__init__.py" in release_files
    assert "aisim_core/__init__.py" in release_files
    assert not any(
        path.split("/", 1)[0] in {"aiconfigurator", "aiconfigurator_core"}
        for path in release_files
    )

    from aisim_core.sdk import RustForwardPassPerfModel

    assert callable(RustForwardPassPerfModel.best_available)
    core_root = resources.files("aisim_core")
    assert not any(
        path.startswith("aisim_core/model_configs/") for path in release_files
    )
    assert core_root.joinpath("data/hf_model_manifest.json").is_file()
    assert core_root.joinpath("systems/h200_sxm.yaml").is_file()
    # Three docs pages tell users that container/deps/requirements.aisimulate.txt
    # provides the `aiconfigurator` command. Remove this check with those pages.
    assert any(
        entry.group == "console_scripts" and entry.name == "aiconfigurator"
        for entry in release.entry_points
    )
    # The operator's Run Job starts the simulator through this command name.
    assert any(
        entry.group == "console_scripts" and entry.name == "aisimulate"
        for entry in release.entry_points
    )


def test_pinned_aisimulate_materializes_shared_host_offload() -> None:
    if sys.version_info < (3, 11) or sys.version_info >= (3, 14):
        pytest.skip("AISimulate supports Python 3.11 through 3.13")

    # Adapters consume the public launch contract; layout identity remains
    # owned by AISimulate rather than a private helper imported by Dynamo.
    from aisim.runner import materialize_engine_launch_config

    config = materialize_engine_launch_config(
        "vllm",
        "",
        {},
        {
            "aic_model_path": "resolved-model",
            "num_gpu_blocks": 4,
            "tensor_parallel_size": 2,
            "kv_cache_bytes_per_token": 1024,
            "kv_bytes_per_token": 4096,
            "native_host_offload": {
                "scope": "cluster_shared",
                "num_host_blocks": 8,
                "h2d_bandwidth_gbps": 7.0,
            },
            "timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        },
        "aggregated",
    )
    engine = config["engine"]
    host = engine["native_host_offload"]
    assert config["tensor_parallel_size"] == 2
    assert engine["kv_cache_bytes_per_token"] == 1024
    assert engine["kv_transfer_bytes_per_token"] == 4096
    assert host["scope"] == "cluster_shared"
    assert host["num_host_blocks"] == 8
    assert host["h2d_bandwidth_gbps"] == 7.0
    assert json.loads(host["kv_layout_id"]) == {
        "model": "resolved-model",
        "backend": "vllm",
        "tp": 2,
        "block_size": engine["block_size"],
        "bytes_per_token": 1024,
    }


def _imports(path: Path) -> Iterator[tuple[str, str | None]]:
    """Yield ``(module, name)`` for each absolute import in a file, at any depth."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, None
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for alias in node.names:
                yield node.module, alias.name
        elif (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", getattr(node.func, "id", None))
            == "import_module"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.args[0].value, None


def test_dynamo_imports_no_retired_aisimulate_module() -> None:
    # An image that ships the tests without the sources would scan nothing.
    assert (AIC_COPY / "task_v2.py").is_file()
    retired = set()
    for path in DYNAMO_SOURCES.rglob("*.py"):
        for module, name in _imports(path):
            dotted = f"{module}.{name}" if name else module
            if any(
                dotted == old or dotted.startswith(f"{old}.") for old in RETIRED_MODULES
            ):
                retired.add(f"{path.relative_to(ROOT)}: {dotted}")
    assert not retired, sorted(retired)


def test_aic_copy_uses_only_names_the_pinned_wheel_has() -> None:
    if sys.version_info < (3, 11) or sys.version_info >= (3, 14):
        pytest.skip("AISimulate supports Python 3.11 through 3.13")
    assert (AIC_COPY / "task_v2.py").is_file()

    # Most of these names are used inside functions, so loading the copy does
    # not show that one is gone after an AISimulate upgrade.
    missing = set()
    for path in AIC_COPY.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: dict[str, ModuleType] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            if node.module.split(".")[0] not in {"aisim", "aisim_core"}:
                continue
            for alias in node.names:
                try:
                    source = importlib.import_module(node.module)
                    found = (
                        getattr(source, alias.name)
                        if hasattr(source, alias.name)
                        else importlib.import_module(f"{node.module}.{alias.name}")
                    )
                except ModuleNotFoundError:
                    missing.add(f"{path.name}: {node.module}.{alias.name}")
                    continue
                if isinstance(found, ModuleType):
                    modules[alias.asname or alias.name] = found
        # ``common.ColumnsAgg`` on a module imported as ``common``.
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in modules
                and not hasattr(modules[node.value.id], node.attr)
            ):
                missing.add(
                    f"{path.name}: {modules[node.value.id].__name__}.{node.attr}"
                )
    assert not missing, sorted(missing)
