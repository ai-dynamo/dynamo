# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts/kustomize-matrix.py"
MODULE_PATH = REPO_ROOT / "scripts/kustomize-matrix.py"
USER_FACING_MANIFEST_ROOTS = (
    REPO_ROOT / "benchmarks",
    REPO_ROOT / "components/src/dynamo/profiler/templates",
    REPO_ROOT / "examples",
    REPO_ROOT / "recipes",
)
LEGACY_VLLM_COMPONENT_NAME = re.compile(
    r"^\s*(?:"
    r"-\s+name:\s*['\"]?Vllm(?:Worker|Prefill(?:Worker)?|Decode(?:Worker)?)['\"]?"
    r"|['\"]?Vllm(?:Worker|Prefill(?:Worker)?|Decode(?:Worker)?)['\"]?\s*:"
    r")\s*(?:#.*)?$"
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def worker_containers(value):
    if isinstance(value, dict):
        command = value.get("command", [])
        args = value.get("args", [])
        if (
            command
            and Path(command[0]).name in {"sh", "bash"}
            and any(
                re.search(r"\bpython3? -m dynamo\.(vllm|sglang)\b", arg) for arg in args
            )
        ):
            yield value
        for child in value.values():
            yield from worker_containers(child)
    elif isinstance(value, list):
        for child in value:
            yield from worker_containers(child)


@pytest.mark.parametrize(
    "manifest, expected_workers",
    [
        ("examples/backends/vllm/deploy/gaie/agg.yaml", 1),
        ("examples/backends/vllm/deploy/gaie/disagg.yaml", 2),
        ("examples/backends/sglang/deploy/gaie/agg.yaml", 1),
        ("recipes/qwen3-0.6b/vllm/agg/gaie/deploy.yaml", 1),
    ],
)
def test_gaie_worker_command_uses_exec(manifest, expected_workers):
    resource = yaml.safe_load((REPO_ROOT / manifest).read_text(encoding="utf-8"))
    containers = list(worker_containers(resource))
    assert len(containers) == expected_workers
    for container in containers:
        assert container["args"][0].lstrip().startswith("exec "), manifest


def test_user_facing_manifests_use_short_vllm_component_names():
    violations = []
    for root in USER_FACING_MANIFEST_ROOTS:
        for path in sorted(root.rglob("*.yaml")):
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if LEGACY_VLLM_COMPONENT_NAME.fullmatch(line):
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{line_number}: {line.strip()}"
                    )

    assert not violations, (
        "user-facing manifests must use worker, prefill, or decode instead of "
        "legacy vLLM component names:\n" + "\n".join(violations)
    )


@pytest.mark.parametrize(
    ("deployment", "expected_worker_names"),
    [
        ("agg-gb200-agentic", {"worker"}),
        ("agg-gb300-agentic", {"worker"}),
        ("agg-h200-agentic", {"worker"}),
        ("disagg-gb300-agentic", {"prefill", "decode"}),
    ],
)
def test_kimi_k3_vllm_recipes_use_short_worker_names(deployment, expected_worker_names):
    """Unprefixed names like PrefillWorker must not escape the vLLM rename."""
    manifest = REPO_ROOT / "recipes/kimi-k3/vllm" / deployment / "deploy.yaml"
    resources = list(yaml.safe_load_all(manifest.read_text(encoding="utf-8")))
    dgd = next(
        resource
        for resource in resources
        if resource and resource.get("kind") == "DynamoGraphDeployment"
    )
    worker_names = {
        component["name"]
        for component in dgd["spec"]["components"]
        if component["type"] != "frontend"
    }

    assert worker_names == expected_worker_names


def load_matrix_module():
    spec = importlib.util.spec_from_file_location("kustomize_matrix", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_kustomization(path: Path, content: str) -> None:
    path.mkdir(parents=True)
    (path / "kustomization.yaml").write_text(content, encoding="utf-8")


def write_template(path: Path, content: str, values: str = "") -> None:
    path.mkdir(parents=True)
    (path / "kustomization.yaml.j2").write_text(content, encoding="utf-8")
    if values:
        (path / "values.yaml").write_text(values, encoding="utf-8")


def write_template_values(path: Path, values: str) -> None:
    path.mkdir(parents=True)
    (path / "values.yaml").write_text(values, encoding="utf-8")


def run_matrix(
    *arguments: str, cwd: Path = REPO_ROOT
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *arguments],
        check=False,
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def mock_kustomize_base_build(kustomize_matrix, monkeypatch, source: Path, output: str):
    def fake_kustomize_build(command, **_):
        assert command == ["kustomize", "build", str(source)]
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(
        kustomize_matrix, "kustomize_command", lambda: ["kustomize", "build"]
    )
    monkeypatch.setattr(kustomize_matrix.subprocess, "run", fake_kustomize_build)


def test_compose_applies_positional_components_and_forwards_options(
    tmp_path, monkeypatch
):
    target = tmp_path / "target"
    write_kustomization(target, "resources: []\n")

    component = tmp_path / "component"
    write_kustomization(
        component,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
    )

    output = tmp_path / "manifest.yaml"
    calls = []

    def fake_run(command, **_):
        calls.append(command)
        generated = Path(command[2]) / "kustomization.yaml"
        assert generated.read_text(encoding="utf-8") == (
            "apiVersion: kustomize.config.k8s.io/v1beta1\n"
            "kind: Kustomization\n"
            "sortOptions:\n"
            "  order: fifo\n"
            "resources:\n"
            '  - "../target"\n'
            "components:\n"
            '  - "../component"\n'
        )
        Path(command[command.index("--output") + 1]).write_text(
            "rendered\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    kustomize_matrix = load_matrix_module()
    monkeypatch.setattr(
        kustomize_matrix, "kustomize_command", lambda: ["kustomize", "build"]
    )
    monkeypatch.setattr(kustomize_matrix.subprocess, "run", fake_run)

    assert (
        kustomize_matrix.compose(
            str(target), [str(component)], ["--output", str(output)]
        )
        == 0
    )

    assert calls[0][:2] == ["kustomize", "build"]
    assert calls[0][3:] == ["--output", str(output)]
    assert output.read_text(encoding="utf-8") == "rendered\n"


def test_compose_requires_target_first():
    result = run_matrix("compose", "--enable-helm")

    assert result.returncode == 2
    assert "the following arguments are required: target" in result.stderr


def test_scan_yaml_uses_name_selectors_for_list_comments():
    kustomize_matrix = load_matrix_module()
    document = kustomize_matrix.scan_yaml(
        "apiVersion: v1\n"
        "kind: ConfigMap\n"
        "metadata:\n"
        "  name: app\n"
        "items:\n"
        "  # Applies to UCX only\n"
        "  - name: UCX_NET_DEVICES\n"
        "    value: mlx5_0:1\n"
    )[0]

    path = ("items", "name=UCX_NET_DEVICES")
    assert document.comments[0].path == path
    assert path in document.targets


def test_unfold_expands_matrix_and_check_detects_stale_overlay(tmp_path):
    recipe = tmp_path / "recipe"
    base = recipe / "kustomize/base"
    write_kustomization(base, "resources:\n  - config-map.yaml\n")
    (base / "config-map.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app\n",
        encoding="utf-8",
    )
    for component_name in ("provider", "telemetry"):
        component = recipe / "components" / component_name
        write_kustomization(
            component,
            "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
        )

    matrix = recipe / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: kustomize/base\n"
        'nameTemplate: "${variant}-${observability}"\n'
        "matrix:\n"
        "  variant:\n"
        "    - name: aws\n"
        "      components:\n"
        "        - components/provider\n"
        "  observability:\n"
        "    - name: otel\n"
        "      components:\n"
        "        - components/telemetry\n",
        encoding="utf-8",
    )

    result = run_matrix("unfold", str(matrix))

    assert result.returncode == 0, result.stderr
    overlay = recipe / "kustomize/overlays/aws-otel/kustomization.yaml"
    assert overlay.read_text(encoding="utf-8") == (
        "# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
        "# SPDX-License-Identifier: Apache-2.0\n\n"
        "# Generated file. For repository contributors, do not edit this checked-in copy.\n"
        "# Regenerate this matrix's public overlays and template Components from the repository root:\n"
        f"# Regenerate: scripts/kustomize-matrix.py unfold {matrix}\n\n"
        "apiVersion: kustomize.config.k8s.io/v1beta1\n"
        "kind: Kustomization\n"
        "sortOptions:\n"
        "  order: fifo\n"
        "resources:\n"
        '  - "../../base"\n'
        "components:\n"
        '  - "../../../components/provider"\n'
        '  - "../../../components/telemetry"\n'
    )
    assert run_matrix("unfold", "--check", str(matrix)).returncode == 0

    overlay.write_text("stale\n", encoding="utf-8")
    result = run_matrix("unfold", "--check", str(matrix))

    assert result.returncode == 1
    assert "Generated Kustomize overlays are stale" in result.stderr

    assert run_matrix("unfold", str(matrix)).returncode == 0
    lf = overlay.read_bytes()
    overlay.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert run_matrix("unfold", "--check", str(matrix)).returncode == 1
    assert run_matrix("unfold", str(matrix)).returncode == 0
    assert overlay.read_bytes() == lf


def test_unfold_materializes_template_component_with_base_and_variant_values(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe"
    base = recipe / "kustomize/base"
    write_kustomization(base, "resources:\n  - resources.yaml\n")
    (base / "resources.yaml").write_text(
        "apiVersion: v1\n"
        "kind: ConfigMap\n"
        "metadata:\n"
        "  name: app-config\n"
        "data:\n"
        "  setting: from-base\n"
        "---\n"
        "apiVersion: nvidia.com/v1alpha1\n"
        "kind: DynamoGraphDeployment\n"
        "metadata:\n"
        "  name: app\n"
        "spec:\n"
        "  replicas: 2\n",
        encoding="utf-8",
    )
    template_root = recipe / "templates/provider"
    write_template(
        template_root,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "patches:\n"
        "  # This comment is copied into the generated Component.\n"
        "  - target:\n"
        "      group: nvidia.com\n"
        "      version: v1alpha1\n"
        "      kind: DynamoGraphDeployment\n"
        "    patch: |\n"
        "      {% set dgd = base.dynamographdeployment | only %}\n"
        "      apiVersion: nvidia.com/v1alpha1\n"
        "      kind: DynamoGraphDeployment\n"
        "      metadata:\n"
        "        name: {{ dgd.metadata.name }}\n"
        "        labels:\n"
        "          setting: {{ base.configmap[values.CONFIG_MAP].data.setting }}\n"
        '          replicas: "{{ dgd.spec.replicas * values.MULTIPLIER }}"\n'
        "  - target:\n"
        "      group: nvidia.com\n"
        "      version: v1alpha1\n"
        "      kind: DynamoGraphDeployment\n"
        "    path: patch.yaml\n",
        "CONFIG_MAP: app-config\nMULTIPLIER: 2\n",
    )
    (template_root / "patch.yaml.j2").write_text(
        "apiVersion: nvidia.com/v1alpha1\n"
        "kind: DynamoGraphDeployment\n"
        "metadata:\n"
        "  name: app\n"
        "  labels:\n"
        "    static-patch: {{ values.STATIC_PATCH }}\n",
        encoding="utf-8",
    )
    (template_root / "nested").mkdir()
    (template_root / "nested/kustomization.yaml.j2").write_text(
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n" "kind: Component\n",
        encoding="utf-8",
    )
    template = template_root / "instance"
    write_template_values(
        template,
        "MODEL_NAME: default-model\nSTATIC_PATCH: default-patch\n",
    )
    (template / "ignored.txt").write_text("not YAML\n", encoding="utf-8")
    matrix = recipe / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: kustomize/base\n"
        'nameTemplate: "${variant}"\n'
        "matrix:\n"
        "  variant:\n"
        "    - name: instance\n"
        "      templates:\n"
        "        - source: templates/provider/instance\n"
        "          path: components/provider\n"
        "      values:\n"
        "        MULTIPLIER: 3\n"
        "        STATIC_PATCH: from-variant\n"
        "        MODEL_NAME: qwen\n",
        encoding="utf-8",
    )

    kustomize_matrix = load_matrix_module()
    mock_kustomize_base_build(
        kustomize_matrix,
        monkeypatch,
        base,
        (base / "resources.yaml").read_text(encoding="utf-8"),
    )
    config = kustomize_matrix.load_matrix(str(matrix))

    kustomize_matrix.unfold_matrix(config, check=False)
    overlay = recipe / "kustomize/overlays/instance/kustomization.yaml"
    component = (
        recipe / "kustomize/overlays/instance/components/provider/kustomization.yaml"
    )
    assert '  - "components/provider"\n' in overlay.read_text(encoding="utf-8")
    rendered_component = component.read_text(encoding="utf-8")
    assert "# Template source: " in rendered_component
    assert rendered_component.count("# SPDX-License-Identifier") == 1
    assert (
        "# This comment is copied into the generated Component." in rendered_component
    )
    parsed_component = yaml.safe_load(rendered_component)
    assert "setting: from-base" in parsed_component["patches"][0]["patch"]
    assert 'replicas: "6"' in parsed_component["patches"][0]["patch"]
    assert parsed_component["patches"][1]["path"] == "patch.yaml"
    rendered_patch = (component.parent / "patch.yaml").read_text(encoding="utf-8")
    assert (
        "# Generated file. For repository contributors, do not edit this checked-in copy.\n"
        "# Regenerate this matrix's public overlays and template Components from the repository root:\n"
        f"# Regenerate: scripts/kustomize-matrix.py unfold {matrix}\n"
        f"# Template source: {template}\n" in rendered_patch
    )
    assert yaml.safe_load(rendered_patch)["metadata"]["labels"]["static-patch"] == (
        "from-variant"
    )
    assert not (component.parent / "nested").exists()
    assert not (component.parent / "ignored.txt").exists()
    assert kustomize_matrix.unfold_matrix(config, check=True) == []


def test_template_bundle_overlays_direct_parent_yaml_files(tmp_path):
    kustomize_matrix = load_matrix_module()
    parent = tmp_path / "templates/aws-efa"
    write_template(
        parent,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "# Parent root\n",
        "FAMILY: efa\nCOUNT: 1\n",
    )
    (parent / "config.yaml.j2").write_text(
        "family: {{ values.FAMILY }}\ncount: {{ values.COUNT }}\n",
        encoding="utf-8",
    )
    (parent / "reverse.yaml").write_text("source: parent\n", encoding="utf-8")
    (parent / "nested").mkdir()
    (parent / "nested/ignored.yaml.j2").write_text("ignored: true\n", encoding="utf-8")
    instance = parent / "p5.48xlarge"
    write_template_values(instance, "COUNT: 16\nINSTANCE: p5.48xlarge\n")
    (instance / "kustomization.yaml").write_text(
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "# Selected root\n",
        encoding="utf-8",
    )
    (instance / "config.yaml").write_text("family: p5\ncount: 16\n", encoding="utf-8")
    (instance / "reverse.yaml.j2").write_text(
        "source: {{ values.INSTANCE }}\n", encoding="utf-8"
    )

    selection = kustomize_matrix.TemplateSelection(
        source=instance, output_path=Path("components/efa")
    )
    bundle = kustomize_matrix.resolve_template_bundle(selection)

    assert bundle.sources == (parent, instance)
    assert bundle.files[Path("kustomization.yaml")] == (instance / "kustomization.yaml")
    assert bundle.files[Path("config.yaml")] == instance / "config.yaml"
    assert bundle.files[Path("reverse.yaml")] == instance / "reverse.yaml.j2"
    assert Path("ignored.yaml") not in bundle.files
    assert kustomize_matrix.template_values(bundle) == {
        "FAMILY": "efa",
        "COUNT": 16,
        "INSTANCE": "p5.48xlarge",
    }

    values = kustomize_matrix.merged_template_values((bundle,), {"COUNT": 24})
    assets = kustomize_matrix.render_template_assets(
        bundle, tmp_path / "component", {}, values
    )
    assert "# Selected root" in kustomize_matrix.render_template_component(
        bundle, {}, values
    )
    assert assets[tmp_path / "component/config.yaml"] == "family: p5\ncount: 16\n"
    assert assets[tmp_path / "component/reverse.yaml"] == "source: p5.48xlarge\n"


def test_template_bundle_rejects_duplicate_output_files(tmp_path):
    kustomize_matrix = load_matrix_module()
    parent = tmp_path / "templates/provider"
    write_template(
        parent,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
    )
    child = parent / "instance"
    child.mkdir()
    (child / "patch.yaml").write_text("kind: ConfigMap\n", encoding="utf-8")
    (child / "patch.yaml.j2").write_text("kind: Secret\n", encoding="utf-8")
    selection = kustomize_matrix.TemplateSelection(
        source=child, output_path=Path("components/provider")
    )

    with pytest.raises(ValueError, match="multiple sources for patch.yaml"):
        kustomize_matrix.resolve_template_bundle(selection)


def test_template_only_and_undefined_values_fail_clearly(tmp_path):
    kustomize_matrix = load_matrix_module()
    resources = kustomize_matrix.ResourceCollection("ConfigMap")
    resources["first"] = {}
    resources["second"] = {}

    with pytest.raises(ValueError, match="exactly one ConfigMap resource"):
        kustomize_matrix.only(resources)

    template = tmp_path / "template"
    write_template(
        template,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "patches:\n"
        "  - patch: |\n"
        "      value: {{ values.NOT_DEFINED }}\n",
    )

    selection = kustomize_matrix.TemplateSelection(
        source=template, output_path=Path("components/provider")
    )
    bundle = kustomize_matrix.resolve_template_bundle(selection)
    with pytest.raises(ValueError, match="NOT_DEFINED"):
        kustomize_matrix.render_template_component(bundle, {}, {})


def test_template_accepts_plain_kustomization(tmp_path):
    kustomize_matrix = load_matrix_module()
    template = tmp_path / "template"
    template.mkdir()
    (template / "kustomization.yaml").write_text(
        "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
        encoding="utf-8",
    )
    selection = kustomize_matrix.TemplateSelection(
        source=template, output_path=Path("components/provider")
    )
    bundle = kustomize_matrix.resolve_template_bundle(selection)

    assert yaml.safe_load(
        kustomize_matrix.render_template_component(bundle, {}, {})
    ) == {
        "apiVersion": "kustomize.config.k8s.io/v1alpha1",
        "kind": "Component",
    }


def test_template_path_is_a_nested_overlay_component_path(tmp_path):
    kustomize_matrix = load_matrix_module()
    template = tmp_path / "template"
    write_template(
        template,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
    )

    selections = kustomize_matrix.resolve_template_selections(
        [{"source": "template", "path": "components/fabric/efa"}],
        tmp_path / ".kustomize-matrix.yaml",
        "templates",
    )

    assert selections[0].source == template
    assert selections[0].output_path == Path("components/fabric/efa")
    with pytest.raises(ValueError, match="under components"):
        kustomize_matrix.resolve_template_selections(
            [{"source": "template", "path": "templates/efa"}],
            tmp_path / ".kustomize-matrix.yaml",
            "templates",
        )
    with pytest.raises(ValueError, match="not a directory"):
        kustomize_matrix.resolve_template_selections(
            [{"source": "template/missing", "path": "components/efa"}],
            tmp_path / ".kustomize-matrix.yaml",
            "templates",
        )


def test_expand_matrix_rejects_overlapping_template_paths(tmp_path):
    base = tmp_path / "base"
    write_kustomization(base, "resources: []\n")
    parent_template = tmp_path / "parent-template"
    child_template = tmp_path / "child-template"
    for template in (parent_template, child_template):
        write_template(
            template,
            "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
        )
    matrix = tmp_path / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: base\n"
        'nameTemplate: "${provider}-${fabric}"\n'
        "matrix:\n"
        "  provider:\n"
        "    - name: aws\n"
        "      templates:\n"
        "        - source: parent-template\n"
        "          path: components/fabric\n"
        "  fabric:\n"
        "    - name: efa\n"
        "      templates:\n"
        "        - source: child-template\n"
        "          path: components/fabric/efa\n",
        encoding="utf-8",
    )

    kustomize_matrix = load_matrix_module()
    config = kustomize_matrix.load_matrix(str(matrix))

    with pytest.raises(
        ValueError,
        match=(
            "variant 'aws-efa' assigns overlapping local Component paths: "
            "components/fabric and components/fabric/efa"
        ),
    ):
        kustomize_matrix.expand_matrix(config)


def test_unfold_rebases_external_template_references(tmp_path, monkeypatch):
    recipe = tmp_path / "recipe"
    base = recipe / "kustomize/base"
    write_kustomization(base, "resources:\n  - deployment.yaml\n")
    (base / "deployment.yaml").write_text(
        "apiVersion: nvidia.com/v1alpha1\n"
        "kind: DynamoGraphDeployment\n"
        "metadata:\n"
        "  name: app\n",
        encoding="utf-8",
    )
    external = recipe / "shared-component"
    write_kustomization(
        external,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "patches:\n"
        "  - target:\n"
        "      group: nvidia.com\n"
        "      version: v1alpha1\n"
        "      kind: DynamoGraphDeployment\n"
        "    patch: |\n"
        "      apiVersion: nvidia.com/v1alpha1\n"
        "      kind: DynamoGraphDeployment\n"
        "      metadata:\n"
        "        name: app\n"
        "        labels:\n"
        "          from-external-component: applies\n",
    )
    external_resource = recipe / "external.yaml"
    external_resource.write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: external\n",
        encoding="utf-8",
    )
    template_root = recipe / "templates/provider"
    write_template(
        template_root,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "# This comment remains in the generated Component.\n"
        "components:\n"
        "  - ../../shared-component\n"
        "resources:\n"
        "  - ../../external.yaml\n",
    )
    template = template_root / "instance"
    template.mkdir()
    matrix = recipe / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: kustomize/base\n"
        'nameTemplate: "${variant}"\n'
        "matrix:\n"
        "  variant:\n"
        "    - name: instance\n"
        "      templates:\n"
        "        - source: templates/provider/instance\n"
        "          path: components/external\n",
        encoding="utf-8",
    )

    kustomize_matrix = load_matrix_module()
    mock_kustomize_base_build(
        kustomize_matrix,
        monkeypatch,
        base,
        (base / "deployment.yaml").read_text(encoding="utf-8"),
    )
    config = kustomize_matrix.load_matrix(str(matrix))

    kustomize_matrix.unfold_matrix(config, check=False)
    component = (
        recipe / "kustomize/overlays/instance/components/external/kustomization.yaml"
    )
    rendered_component = component.read_text(encoding="utf-8")
    assert "# This comment remains in the generated Component." in rendered_component
    parsed_component = yaml.safe_load(rendered_component)
    assert parsed_component["components"] == ["../../../../../shared-component"]
    assert parsed_component["resources"] == ["../../../../../external.yaml"]


def test_unfold_preserves_component_moved_below_its_previous_path(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe"
    base = recipe / "kustomize/base"
    write_kustomization(base, "resources:\n  - config-map.yaml\n")
    (base / "config-map.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app\n",
        encoding="utf-8",
    )
    template_root = recipe / "templates/provider"
    write_template(
        template_root,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\nkind: Component\n",
    )
    template = template_root / "instance"
    template.mkdir()
    matrix = recipe / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: kustomize/base\n"
        'nameTemplate: "${variant}"\n'
        "matrix:\n"
        "  variant:\n"
        "    - name: instance\n"
        "      templates:\n"
        "        - source: templates/provider/instance\n"
        "          path: components/fabric\n",
        encoding="utf-8",
    )

    kustomize_matrix = load_matrix_module()
    mock_kustomize_base_build(
        kustomize_matrix,
        monkeypatch,
        base,
        (base / "config-map.yaml").read_text(encoding="utf-8"),
    )

    config = kustomize_matrix.load_matrix(str(matrix))
    kustomize_matrix.unfold_matrix(config, check=False)
    component = recipe / "kustomize/overlays/instance/components/fabric"
    assert (component / "kustomization.yaml").exists()

    matrix.write_text(
        matrix.read_text(encoding="utf-8").replace(
            "path: components/fabric", "path: components/fabric/efa"
        ),
        encoding="utf-8",
    )
    config = kustomize_matrix.load_matrix(str(matrix))
    kustomize_matrix.unfold_matrix(config, check=False)

    assert not (component / "kustomization.yaml").exists()
    assert (component / "efa/kustomization.yaml").exists()
    assert kustomize_matrix.unfold_matrix(config, check=True) == []


def test_render_uses_leaf_component_and_preserves_source_comments(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe"
    base = recipe / "kustomize/base"
    write_kustomization(base, "resources:\n  - config-map.yaml\n")
    (base / "config-map.yaml").write_text(
        "apiVersion: v1\n"
        "kind: ConfigMap\n"
        "metadata:\n"
        "  name: app\n"
        "data:\n"
        "  # Base comment\n"
        "  source: base\n",
        encoding="utf-8",
    )
    parent = recipe / "components/parent"
    write_kustomization(
        parent,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "patches:\n"
        "  - target:\n"
        "      version: v1\n"
        "      kind: ConfigMap\n"
        "    path: patch.yaml\n",
    )
    (parent / "patch.yaml").write_text(
        "# Generated file. For repository contributors, do not edit this checked-in copy.\n"
        "# Regenerate this matrix's public overlays and template Components from the repository root:\n"
        "# Regenerate: scripts/kustomize-matrix.py unfold recipe/.kustomize-matrix.yaml\n"
        "# Template source: recipe/templates/provider/instance\n"
        "apiVersion: v1\n"
        "kind: ConfigMap\n"
        "metadata:\n"
        "  name: component\n"
        "data:\n"
        "  # Parent comment\n"
        "  parent: value\n",
        encoding="utf-8",
    )
    leaf = recipe / "components/leaf"
    write_kustomization(
        leaf,
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "components:\n"
        "  - ../parent\n"
        "patches:\n"
        "  - path: patch.yaml\n",
    )
    (leaf / "patch.yaml").write_text(
        "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: app\ndata:\n  leaf: value\n",
        encoding="utf-8",
    )
    matrix = recipe / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: kustomize/base\n"
        'nameTemplate: "${variant}"\n'
        "matrix:\n"
        "  variant:\n"
        "    - name: aws-efa-p8d16\n"
        "      components:\n"
        "        - components/leaf\n",
        encoding="utf-8",
    )

    def fake_kustomize_build(command, **_):
        assert command[:2] == ["kustomize", "build"]
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=(
                "data:\n"
                "  source: base\n"
                "  parent: value\n"
                "  leaf: value\n"
                "metadata:\n"
                "  name: app\n"
                "kind: ConfigMap\n"
                "apiVersion: v1\n"
            ),
            stderr="",
        )

    kustomize_matrix = load_matrix_module()
    monkeypatch.setattr(
        kustomize_matrix, "generate_kustomize_openapi", lambda *, check: None
    )
    monkeypatch.setattr(
        kustomize_matrix, "kustomize_command", lambda: ["kustomize", "build"]
    )
    monkeypatch.setattr(kustomize_matrix.subprocess, "run", fake_kustomize_build)
    matrix_path = matrix

    def unfold(*, check=False, clean=False):
        return kustomize_matrix.unfold_matrix(
            kustomize_matrix.load_matrix(str(matrix_path)), check=check, clean=clean
        )

    def render(*, check=False, clean=False):
        return kustomize_matrix.render_matrix(
            kustomize_matrix.load_matrix(str(matrix_path)), check=check, clean=clean
        )

    unfold()
    render()

    rendered = (recipe / "deploy-aws-efa-p8d16.yaml").read_text(encoding="utf-8")
    assert (
        "# Generated file. For repository contributors, do not edit this checked-in copy.\n"
        "# Regenerate every public overlay and rendered manifest of this matrix (from the repository root):\n"
        f"#   scripts/kustomize-matrix.py unfold {matrix}\n"
        f"#   scripts/kustomize-matrix.py render {matrix}\n"
        "# Inspect only this Kustomize overlay (from the repository root):\n"
        f"#   kustomize build {recipe / 'kustomize/overlays/aws-efa-p8d16'}\n"
        "# You may edit a copy before applying it.\n" in rendered
    )
    assert "# Base comment\n  source: base" in rendered
    assert "# Parent comment\n  parent: value" in rendered
    assert rendered.count("# Generated file.") == 1
    assert rendered.count("# Template source:") == 0
    assert "  leaf: value" in rendered
    assert "  parent: value" in rendered

    matrix.write_text(
        matrix.read_text(encoding="utf-8").replace("aws-efa-p8d16", "renamed"),
        encoding="utf-8",
    )
    unfold()
    render()
    assert not (recipe / "deploy-aws-efa-p8d16.yaml").exists()
    assert (recipe / "deploy-renamed.yaml").exists()
    assert render(check=True) == []

    manifest = recipe / "deploy-renamed.yaml"
    lf = manifest.read_bytes()
    manifest.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert render(check=True) == [manifest]
    render()
    assert manifest.read_bytes() == lf

    relocated_matrix = recipe / "relocated-matrix.yaml"
    matrix.rename(relocated_matrix)
    relocated_matrix.write_text(
        relocated_matrix.read_text(encoding="utf-8").replace("renamed", "current"),
        encoding="utf-8",
    )
    matrix_path = relocated_matrix

    unfold()
    stale_overlays = unfold(check=True)
    assert recipe / "kustomize/overlays/renamed/kustomization.yaml" in stale_overlays
    assert (recipe / "kustomize/overlays/renamed").exists()

    unfold(clean=True)
    assert not (recipe / "kustomize/overlays/renamed").exists()

    stale_manifests = render(check=True)
    assert recipe / "deploy-renamed.yaml" in stale_manifests
    render(clean=True)
    assert not (recipe / "deploy-renamed.yaml").exists()
    assert (recipe / "deploy-current.yaml").exists()

    manual_manifest = recipe / "deploy-manual.yaml"
    manual_manifest.write_text("apiVersion: v1\nkind: ConfigMap\n", encoding="utf-8")
    render(clean=True)
    assert manual_manifest.exists()


def test_help():
    result = run_matrix("--help")

    assert result.returncode == 0
    assert "{unfold,render,check,compose}" in result.stdout


def test_sort_options_default_and_opt_in():
    """A matrix without `sortOptions` keeps fifo; only an opt-in matrix differs."""
    module = load_matrix_module()

    # Omitted -> byte-identical to the repository-wide default, so existing
    # matrices regenerate unchanged.
    assert module.parse_sort_options(None) == "sortOptions:\n  order: fifo"

    # Opt-in renders a legacy block with explicit kind ordering. Kustomize applies
    # sortOptions from the kustomization being built, so this only works when the
    # generated overlay carries it -- a base cannot set it.
    rendered = module.parse_sort_options(
        {
            "order": "legacy",
            "legacySortOptions": {
                "orderFirst": ["ResourceClaimTemplate", "ComputeDomain"],
                "orderLast": [],
            },
        }
    )
    assert rendered == (
        "sortOptions:\n"
        "  order: legacy\n"
        "  legacySortOptions:\n"
        '    orderFirst: ["ResourceClaimTemplate", "ComputeDomain"]\n'
        "    orderLast: []"
    )


@pytest.mark.parametrize(
    "raw, message",
    [
        ({}, "non-empty mapping"),
        ({"order": "alphabetical"}, "must be fifo or legacy"),
        ({"order": "fifo", "legacySortOptions": {}}, "requires order: legacy"),
        ({"order": "legacy", "nope": 1}, "unsupported sortOptions key"),
        (
            {"order": "legacy", "legacySortOptions": {"orderFirst": "Secret"}},
            "must be a list of kinds",
        ),
        # An empty (or all-null) mapping would render `legacySortOptions:` with no
        # children, which parses back as null -- not an empty mapping -- and lets
        # Kustomize fall back to its own hardcoded legacy ordering.
        (
            {"order": "legacy", "legacySortOptions": {}},
            "must set orderFirst or orderLast",
        ),
        (
            {"order": "legacy", "legacySortOptions": {"orderFirst": None}},
            "must set orderFirst or orderLast",
        ),
    ],
)
def test_sort_options_rejects_invalid_input(raw, message):
    module = load_matrix_module()
    with pytest.raises(ValueError, match=message):
        module.parse_sort_options(raw)


def _kustomize_build_argv():
    """Real Kustomize, so the test asserts what users get, not what we emit."""
    for argv in (["kustomize", "build"], ["kubectl", "kustomize"]):
        if shutil.which(argv[0]):
            return argv
    return None


@pytest.mark.parametrize(
    "variant_sort_options, expected_order",
    [
        # fifo keeps authored order, so the claim template lands last.
        ("", ["ComputeDomain", "DynamoGraphDeployment", "ResourceClaimTemplate"]),
        # The opt-in puts the claim template before the DGD that claims it.
        (
            "      sortOptions:\n"
            "        order: legacy\n"
            "        legacySortOptions:\n"
            "          orderFirst: [ResourceClaimTemplate, ComputeDomain]\n"
            "          orderLast: []\n",
            ["ResourceClaimTemplate", "ComputeDomain", "DynamoGraphDeployment"],
        ),
    ],
    ids=["default-fifo", "opt-in-legacy"],
)
def test_sort_options_control_rendered_resource_order(
    tmp_path, variant_sort_options, expected_order
):
    """Render with real Kustomize and assert the order the user receives.

    The unit tests cover the emitted YAML. Only a real build proves the property
    the feature exists for: the claim template comes before the DGD.
    """
    argv = _kustomize_build_argv()
    if argv is None:
        pytest.skip("no kustomize or kubectl on PATH")

    recipe = tmp_path / "recipe"
    base = recipe / "kustomize/base"
    write_kustomization(base, "resources:\n  - deploy.yaml\n")
    (base / "deploy.yaml").write_text(
        "apiVersion: resource.nvidia.com/v1beta1\n"
        "kind: ComputeDomain\n"
        "metadata:\n  name: cd\n"
        "---\n"
        "apiVersion: nvidia.com/v1beta1\n"
        "kind: DynamoGraphDeployment\n"
        "metadata:\n  name: dgd\n",
        encoding="utf-8",
    )
    component = recipe / "kustomize/components/claim"
    component.mkdir(parents=True)
    (component / "kustomization.yaml").write_text(
        "apiVersion: kustomize.config.k8s.io/v1alpha1\n"
        "kind: Component\n"
        "resources:\n  - rct.yaml\n",
        encoding="utf-8",
    )
    (component / "rct.yaml").write_text(
        "apiVersion: resource.k8s.io/v1\n"
        "kind: ResourceClaimTemplate\n"
        "metadata:\n  name: rct\n",
        encoding="utf-8",
    )

    matrix = recipe / ".kustomize-matrix.yaml"
    matrix.write_text(
        "source: kustomize/base\n"
        'nameTemplate: "${variant}"\n'
        "matrix:\n"
        "  variant:\n"
        "    - name: claimed\n"
        "      components:\n"
        "        - kustomize/components/claim\n" + variant_sort_options,
        encoding="utf-8",
    )

    module = load_matrix_module()
    module.unfold_matrix(module.load_matrix(str(matrix)), check=False, clean=False)

    overlay = recipe / "kustomize/overlays/claimed"
    result = subprocess.run(
        [*argv, str(overlay)], capture_output=True, text=True, check=True
    )
    order = [
        line.split(":", 1)[1].strip()
        for line in result.stdout.splitlines()
        if line.startswith("kind:")
    ]
    assert order == expected_order
