# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the Python and Rust pins on one published AISim release."""

from __future__ import annotations

import json
import sys
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

pytestmark = [
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.planner,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]

ROOT = Path(__file__).resolve().parents[2]
AISIMULATE_REQUIREMENTS = ROOT / "container/deps/requirements.aisimulate.txt"
LOCKFILES = (
    ROOT / "Cargo.lock",
    ROOT / "lib/bindings/python/Cargo.lock",
)
# crates.io checksum of aisim-core 0.15.0, built from ai-dynamo/aisim@2eb0868a65.
AISIM_CORE_CHECKSUM = "0dbb371c57601af1b0c9b8834247fe8b445b4111a414e706ba8fcd01fde38e60"
OPERATOR_AISIMULATE = ROOT / "deploy/operator/internal/aisimulate"


def _root_configs() -> tuple[dict, dict]:
    with (ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    with (ROOT / "Cargo.toml").open("rb") as handle:
        cargo = tomllib.load(handle)
    return pyproject, cargo


def _python_requirement(pyproject: dict) -> Requirement:
    matches = [
        Requirement(requirement)
        for requirement in pyproject["project"]["dependencies"]
        if canonicalize_name(Requirement(requirement).name) == "aisim"
    ]
    assert len(matches) == 1, "ai-dynamo must declare one AISimulate dependency"
    return matches[0]


def _requirements_file_aisimulate_requirement(path: Path) -> Requirement:
    matches: list[Requirement] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement or requirement.startswith("--"):
            continue
        parsed = Requirement(requirement)
        if canonicalize_name(parsed.name) == "aisim":
            matches.append(parsed)
    assert len(matches) == 1, f"{path} must declare one AISimulate dependency"
    return matches[0]


def _exact_version(requirement: Requirement) -> Version:
    assert requirement.url is None, "AISimulate must resolve from PyPI"
    specifiers = list(requirement.specifier)
    assert (
        len(specifiers) == 1 and specifiers[0].operator == "=="
    ), "AISimulate must use one exact PyPI version"
    return Version(specifiers[0].version)


def _locked_cargo_version(path: Path) -> Version:
    with path.open("rb") as handle:
        packages = tomllib.load(handle)["package"]
    matches = [package for package in packages if package["name"] == "aisim-core"]
    assert len(matches) == 1, f"expected one aisim-core package in {path}"

    package = matches[0]
    assert (
        package.get("source") == "registry+https://github.com/rust-lang/crates.io-index"
    ), f"{path} must lock the published crates.io aisim-core"
    assert package.get("checksum") == AISIM_CORE_CHECKSUM
    return Version(str(package["version"]))


def test_dynamo_pins_matching_published_aisim_versions() -> None:
    pyproject, cargo = _root_configs()
    python_requirement = _python_requirement(pyproject)
    python_version = _exact_version(python_requirement)
    container_requirement = _requirements_file_aisimulate_requirement(
        AISIMULATE_REQUIREMENTS
    )

    assert python_requirement.marker is not None
    environment = default_environment()
    environment["python_version"] = "3.10"
    assert not python_requirement.marker.evaluate(environment)
    environment["python_version"] = "3.11"
    assert python_requirement.marker.evaluate(environment)
    environment["python_version"] = "3.12"
    assert python_requirement.marker.evaluate(environment)
    environment["python_version"] = "3.13"
    assert python_requirement.marker.evaluate(environment)
    environment["python_version"] = "3.14"
    assert python_requirement.marker.evaluate(environment)
    assert container_requirement.marker is None
    assert _exact_version(container_requirement) == python_version
    with (ROOT / "benchmarks/pyproject.toml").open("rb") as handle:
        benchmarks = tomllib.load(handle)
    assert _exact_version(_python_requirement(benchmarks)) == python_version
    assert "aisim" not in pyproject.get("tool", {}).get("uv", {}).get("sources", {})

    cargo_dependency = cargo["workspace"]["dependencies"]["aisim-core"]
    assert not {"path", "git", "rev", "branch", "tag"} & cargo_dependency.keys()
    cargo_requirement = str(cargo_dependency["version"])
    assert cargo_requirement.startswith(
        "="
    ), "aisim-core must use one exact source version"
    cargo_version = Version(cargo_requirement.removeprefix("="))

    with (ROOT / "lib/bindings/python/Cargo.toml").open("rb") as handle:
        bindings = tomllib.load(handle)
    bindings_dependency = bindings["dependencies"]["aisim-core"]
    assert not {"path", "git", "rev", "branch", "tag"} & bindings_dependency.keys()
    assert bindings_dependency["version"] == cargo_requirement

    for manifest in (cargo, bindings):
        assert "aisim-core" not in manifest.get("patch", {}).get("crates-io", {})
    assert "aisim-core" not in cargo["workspace"].get("metadata", {}).get(
        "artifactory", {}
    ).get("dependencies", {})
    assert cargo_version == python_version
    assert all(_locked_cargo_version(path) == cargo_version for path in LOCKFILES)


def test_operator_schema_exports_the_published_aisim_version() -> None:
    pinned = str(
        _exact_version(
            _requirements_file_aisimulate_requirement(AISIMULATE_REQUIREMENTS)
        )
    )
    snapshot = OPERATOR_AISIMULATE / "schemas" / f"{pinned}.json"
    assert snapshot.is_file(), f"commit the published AISim {pinned} schema snapshot"
    latest = (OPERATOR_AISIMULATE / "schemas/latest.json").read_text(encoding="utf-8")
    assert latest == snapshot.read_text(encoding="utf-8")
    assert f"AISim {pinned} published distribution;" in json.loads(latest)["$comment"]
    assert f'const SchemaVersion = "{pinned}"' in (
        OPERATOR_AISIMULATE / "schema_version.go"
    ).read_text(encoding="utf-8")


def test_container_stages_the_published_aisim_wheel_through_its_pypi_stub() -> None:
    pyproject, _ = _root_configs()
    python_version = _exact_version(_python_requirement(pyproject))
    container_version = _exact_version(
        _requirements_file_aisimulate_requirement(AISIMULATE_REQUIREMENTS)
    )
    wheel_builder = (ROOT / "container/templates/wheel_builder.Dockerfile").read_text(
        encoding="utf-8"
    )

    assert container_version == python_version
    assert "container/deps/build_aisimulate.py" not in wheel_builder
    assert not (ROOT / "container/deps/build_aisimulate.py").exists()
    assert "--source /opt/aisim-source" not in wheel_builder
    assert "python -m pip wheel" in wheel_builder
    assert (
        "--no-deps" in wheel_builder and "--wheel-dir /opt/dynamo/dist" in wheel_builder
    )
    assert (
        "--requirement /opt/dynamo/container/deps/requirements.aisimulate.txt"
        in wheel_builder
    )
    assert "pypi.nvidia.com/aisim" not in wheel_builder
    assert (
        "for whl in /opt/dynamo/dist/ai_dynamo_runtime*.whl /opt/dynamo/dist/aisim-*.whl"
        not in wheel_builder
    )
    vllm_runtime = (ROOT / "container/templates/vllm_runtime.Dockerfile").read_text(
        encoding="utf-8"
    )
    assert (
        "uv pip install {{ pip_target }} --no-deps /opt/dynamo/wheelhouse/aisim-*.whl"
        in vllm_runtime
    )
    assert "COPY aisimulate" not in wheel_builder
    assert "/opt/dynamo/aisimulate" not in wheel_builder
    assert not (ROOT / "aisimulate").exists()


def test_planner_ci_image_collects_unified_cli_e2e_tests() -> None:
    planner_dockerfile = ROOT / "container/templates/planner.Dockerfile"
    if not planner_dockerfile.is_file():
        pytest.skip("planner Dockerfile is not staged in this component image")
    planner_template = planner_dockerfile.read_text(encoding="utf-8")

    assert "components/src/dynamo/replay/tests/e2e" in planner_template
    assert "components/src/dynamo/replay/tests/test_main.py" not in planner_template


def test_installed_aisimulate_matches_the_declared_release() -> None:
    if sys.version_info < (3, 11):
        pytest.skip("AISimulate requires Python 3.11 or newer")
    pyproject, _ = _root_configs()
    expected = _exact_version(_python_requirement(pyproject))

    assert Version(metadata.version("aisim")) == expected


def test_ai_dynamo_registers_only_its_aisimulate_providers() -> None:
    pyproject, _ = _root_configs()
    project = pyproject["project"]

    extras = set(project.get("optional-dependencies", {}))
    assert {"sweeper", "simulate", "simulation"}.isdisjoint(extras)
    assert project["entry-points"]["aisim.sweep_config_providers"] == {
        "dynamo.planner": "dynamo.planner.simulation:create_provider",
        "dynamo.router": "dynamo.router.simulation:create_provider",
    }
    assert project["entry-points"]["aisim.runner_factories"] == {
        "dynamo": "dynamo.replay.simulation:DynamoReplayRunnerFactory"
    }
    assert project["entry-points"]["aisim.config_adapters"] == {
        "dynamo.planner": "dynamo.planner.simulation:create_provider",
        "dynamo.router": "dynamo.router.simulation:create_provider",
    }
