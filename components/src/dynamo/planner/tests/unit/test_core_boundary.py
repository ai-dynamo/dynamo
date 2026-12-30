# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The planner core must not import its Dynamo integration.

The core (scaling algorithms, plugin framework, configuration, environment
interfaces) is meant to work without Dynamo. AISim is an allowed dependency: it
owns the engine performance model. The integration implements the core's
interfaces for Dynamo and may import the core, not the other way round.

A module belongs to the core unless ``INTEGRATION`` lists it. ``KNOWN_IMPORTS``
holds the imports that still cross the boundary. Remove an entry when its import
is gone; do not add one.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import dynamo.global_planner
import dynamo.planner

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

ROOTS = {
    "dynamo.planner": Path(dynamo.planner.__file__).parent,
    "dynamo.global_planner": Path(dynamo.global_planner.__file__).parent,
}

# Modules, or packages with everything below them. The two root packages belong
# here as well: their ``__init__`` files re-export connectors.
INTEGRATION = {
    "dynamo.planner.__main__",
    "dynamo.planner.connectors.clients",
    "dynamo.planner.connectors.global_planner",
    "dynamo.planner.connectors.kubernetes",
    "dynamo.planner.connectors.mdc",
    "dynamo.planner.connectors.virtual",
    "dynamo.planner.core.planner_factory",
    "dynamo.planner.environment.metrics_provider.prometheus_traffic_provider",
    "dynamo.planner.environment.metrics_provider.runtime_provider",
    "dynamo.planner.environment.runtime",
    "dynamo.planner.monitoring.aic_estimator",
    "dynamo.planner.monitoring.aic_interpolation",
    "dynamo.planner.monitoring.burst_signals",
    "dynamo.planner.monitoring.dgd_roles",
    "dynamo.planner.monitoring.dgd_services",
    "dynamo.planner.monitoring.perf_metrics",
    "dynamo.planner.monitoring.traffic_metrics",
    "dynamo.planner.offline.replay_adapter",
    "dynamo.planner.offline.replay_signals",
    "dynamo.planner.retune",
    "dynamo.planner.simulation",
    "dynamo.global_planner.__main__",
    "dynamo.global_planner.kubernetes_capacity_manager",
    "dynamo.global_planner.managed_handler",
    "dynamo.global_planner.managed_kubernetes",
    "dynamo.global_planner.scale_handler",
}
FOREIGN_PACKAGES = ("dynamo", "kubernetes")

KNOWN_IMPORTS: set[tuple[str, str]] = {
    ("dynamo.planner.config.planner_config", "dynamo.common.ais_perf_model"),
    ("dynamo.planner.config.planner_config", "dynamo.llm"),
    ("dynamo.planner.config.planner_config", "dynamo.planner.retune.domains"),
    ("dynamo.planner.core.adapters", "dynamo.common.forward_pass_metrics"),
    ("dynamo.planner.core.adapters", "dynamo.planner.monitoring.perf_metrics"),
    ("dynamo.planner.core.base", "dynamo.common.utils.prometheus"),
    ("dynamo.planner.core.base", "dynamo.planner.connectors.kubernetes"),
    ("dynamo.planner.core.base", "dynamo.planner.retune.live.bootstrap"),
    ("dynamo.planner.core.base", "dynamo.planner.retune.live.contracts"),
    ("dynamo.planner.core.base", "dynamo.planner.retune.live.kube"),
    ("dynamo.planner.core.base", "dynamo.planner.retune.live.state"),
    ("dynamo.planner.core.base", "dynamo.runtime"),
    ("dynamo.planner.core.load_scaling", "dynamo.common.forward_pass_metrics"),
    ("dynamo.planner.core.perf_model.ais_adapter", "dynamo._internal.ais"),
    ("dynamo.planner.core.perf_model.ais_adapter", "dynamo.common.ais_perf_model"),
    (
        "dynamo.planner.core.perf_model.ais_adapter",
        "dynamo.common.forward_pass_metrics",
    ),
    ("dynamo.planner.core.perf_model.engine_query", "dynamo._internal.ais"),
    (
        "dynamo.planner.core.perf_model.engine_query",
        "dynamo.common.forward_pass_metrics",
    ),
    ("dynamo.planner.core.state_machine", "dynamo.common.forward_pass_metrics"),
    ("dynamo.planner.core.types", "dynamo.common.forward_pass_metrics"),
    (
        "dynamo.planner.plugins.builtins.local_planner",
        "dynamo.common.forward_pass_metrics",
    ),
    (
        "dynamo.planner.plugins.orchestrator.engine_adapter",
        "dynamo.common.forward_pass_metrics",
    ),
    (
        "dynamo.planner.plugins.orchestrator.engine_adapter",
        "dynamo.planner.retune.controller",
    ),
    (
        "dynamo.planner.plugins.orchestrator.engine_adapter",
        "dynamo.planner.retune.live.contracts",
    ),
    ("dynamo.planner.reconfiguration", "dynamo.planner.retune.domains"),
    ("dynamo.planner.reconfiguration", "dynamo.runtime"),
}


def _is_under(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def _is_integration(module: str) -> bool:
    return module in ROOTS or any(_is_under(module, entry) for entry in INTEGRATION)


def _modules() -> dict[str, Path]:
    """Planner modules by name; a package is its ``__init__`` file."""
    modules = {}
    for package, root in ROOTS.items():
        for path in root.rglob("*.py"):
            parts = path.relative_to(root).with_suffix("").parts
            if not {"tests", "examples", "_version"} & set(parts):
                name = ".".join((package, *parts))
                modules[name.removesuffix(".__init__")] = path
    return modules


def _imports(node: ast.AST, package: str) -> set[tuple[str, str]]:
    """``(source, name)`` of every import, type-only and function-level ones too."""
    found = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            found |= {(alias.name, "") for alias in child.names}
        elif isinstance(child, ast.ImportFrom):
            source = child.module or ""
            if child.level:
                parents = package.split(".")
                parents = parents[: len(parents) - child.level + 1]
                source = ".".join([*parents, *filter(None, [source])])
            found |= {(source, alias.name) for alias in child.names}
        elif (
            isinstance(child, ast.Call)
            and "import_module"
            in (getattr(child.func, "attr", ""), getattr(child.func, "id", ""))
            and isinstance(child.args[0], ast.Constant)
        ):
            found.add((str(child.args[0].value), ""))
        found |= _imports(child, package)
    return found


def _crossing_imports() -> set[tuple[str, str]]:
    modules = _modules()
    crossing = set()
    for module, path in modules.items():
        if _is_integration(module):
            continue
        is_package = path.name == "__init__.py"
        package = module if is_package else module.rpartition(".")[0]
        for source, name in _imports(ast.parse(path.read_text()), package):
            submodule = f"{source}.{name}"
            target = submodule if submodule in modules or source == "dynamo" else source
            foreign = any(_is_under(target, root) for root in FOREIGN_PACKAGES)
            if foreign and (target not in modules or _is_integration(target)):
                crossing.add((module, target))
    return crossing


def test_core_does_not_import_the_dynamo_integration():
    crossing = _crossing_imports()
    assert crossing - KNOWN_IMPORTS == set(), "the core must not import these"
    assert KNOWN_IMPORTS - crossing == set(), "remove these from KNOWN_IMPORTS"
