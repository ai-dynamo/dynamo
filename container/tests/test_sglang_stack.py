# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published dependency preservation, without importing an inference engine."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import venv
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest

from container import check_sglang_stack as stack
from container.deps.sglang import prune_runtime_packages as prune

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


@dataclass
class Distribution:
    version: str = "published-version"
    record: str = "original-wheel-record"

    def read_text(self, filename):
        return self.record if filename == "RECORD" else None


@pytest.fixture
def published_stack(monkeypatch, tmp_path):
    roots = {}
    for name in ("sglang", "flashinfer", "deep_gemm", "xgrammar", "nixl"):
        root = tmp_path / "source" / "python" / name
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("# Published source\n")
        roots[name] = root
    for relative in (
        "srt/tokenizer/ergo_tokenizer.py",
        "srt/entrypoints/openai/chat_encoding.py",
        "srt/entrypoints/openai/chat_encoding_adapters.py",
        "srt/entrypoints/openai/encoding_ergo.py",
    ):
        path = roots["sglang"] / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Published Ergo feature\n")
    distributions = {
        name: Distribution()
        for name in (
            "sglang",
            "flashinfer-python",
            "xgrammar",
            "torch",
            "triton",
            "nixl-cu13",
        )
    }

    def distribution(name):
        if name not in distributions:
            raise stack.metadata.PackageNotFoundError(name)
        return distributions[name]

    def find_spec(name):
        if name not in roots:
            return None
        return SimpleNamespace(submodule_search_locations=[str(roots[name])])

    monkeypatch.setattr(stack.metadata, "distribution", distribution)
    monkeypatch.setattr(stack, "find_spec", find_spec)
    monkeypatch.setenv("SGLANG_BUILD_COMMIT", "published-revision")
    return roots, distributions


def _snapshot(path: Path) -> Path:
    path.write_text(json.dumps(stack.identity("published-revision")))
    return path


def test_accepts_published_versions_and_nixl_cu13_without_old_private_pins(
    published_stack, tmp_path
):
    snapshot = _snapshot(tmp_path / "stack.json")
    result = json.loads(snapshot.read_text())
    assert result["distributions"]["nixl"] is None
    assert result["distributions"]["nixl-cu13"]["version"] == "published-version"
    assert result["modules"]["sgl_kernel"] is None
    assert result["ergo"]["source_receipts"] == {}
    stack.verify(snapshot, "published-revision")


@pytest.mark.parametrize("name", ["torch", "flashinfer-python", "nixl-cu13"])
def test_rejects_replaced_published_distribution(published_stack, tmp_path, name):
    _, distributions = published_stack
    snapshot = _snapshot(tmp_path / "stack.json")
    distributions[name].version = "replaced-version"
    with pytest.raises(ValueError, match="changed the published SGLang stack"):
        stack.verify(snapshot, "published-revision")


def test_rejects_modified_source_even_when_wheel_record_is_unchanged(
    published_stack, tmp_path
):
    roots, _ = published_stack
    snapshot = _snapshot(tmp_path / "stack.json")
    (roots["deep_gemm"] / "__init__.py").write_text("# Replaced source overlay\n")
    with pytest.raises(ValueError, match="changed the published SGLang stack"):
        stack.verify(snapshot, "published-revision")


def test_rejects_new_kernel_distribution(published_stack, tmp_path):
    _, distributions = published_stack
    snapshot = _snapshot(tmp_path / "stack.json")
    distributions["sglang-kernel"] = Distribution()
    with pytest.raises(ValueError, match="changed the published SGLang stack"):
        stack.verify(snapshot, "published-revision")


def test_requires_metadata_for_present_nixl_module(published_stack):
    _, distributions = published_stack
    del distributions["nixl-cu13"]
    with pytest.raises(ValueError, match="neither nixl nor nixl-cu13"):
        stack.identity("published-revision")


def test_requires_ergo_adapter_files(published_stack):
    roots, _ = published_stack
    (roots["sglang"] / "srt/entrypoints/openai/encoding_ergo.py").unlink()
    with pytest.raises(ValueError, match="missing Ergo support"):
        stack.identity("published-revision")


def test_requires_published_source_revision(published_stack, monkeypatch):
    monkeypatch.setenv("SGLANG_BUILD_COMMIT", "another-revision")
    with pytest.raises(ValueError, match="Expected SGLANG_BUILD_COMMIT"):
        stack.identity("published-revision")


def test_checks_optional_overlay_receipt_when_present(published_stack):
    roots, _ = published_stack
    marker = roots["sglang"].parent.parent / "SOURCE_COMMIT"
    marker.write_text("another-revision\n")
    with pytest.raises(ValueError, match="source receipt disagrees"):
        stack.identity("published-revision")


@pytest.mark.timeout(30)
def test_dev_pip_launchers_use_the_copied_module_without_changing_it(tmp_path):
    # An actual pip module plus an incompatible old console script reproduces
    # the image's ensurepip/copy mismatch without installing any packages.
    environment = tmp_path / "copied venv"
    venv.EnvBuilder(with_pip=False).create(environment)
    python = environment / "bin/python"
    process_env = {
        "PATH": os.defpath,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_CONFIG_FILE": os.devnull,
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    }
    site_packages = Path(
        subprocess.check_output(
            [
                str(python),
                "-c",
                'import sysconfig; print(sysconfig.get_path("purelib"))',
            ],
            text=True,
            timeout=5,
        ).strip()
    )
    distribution = metadata.distribution("pip")
    module = site_packages / "pip"
    shutil.copytree(distribution.locate_file("pip"), module)
    launcher = environment / "bin/pip"
    launcher.write_text("from pip._internal.cli.main import cli\n")
    broken = subprocess.run(
        [str(python), str(launcher), "--version"],
        env=process_env,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert broken.returncode != 0 and "cannot import name 'cli'" in broken.stderr
    before = {
        path.relative_to(module): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in module.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }

    template = (Path(__file__).parents[1] / "templates/dev.Dockerfile").read_text()
    loop = re.search(
        r"    for pip_cmd in pip pip3 pip\$\{PYTHON_VERSION\}; do \\\n.*?    done && \\\n",
        template,
        re.DOTALL,
    )
    assert loop is not None
    repair = loop[0].rsplit("done", 1)[0] + "done"
    subprocess.run(
        ["bash", "-e", "-c", repair],
        env={
            **process_env,
            "VIRTUAL_ENV": str(environment),
            "PYTHON_VERSION": f"{sys.version_info.major}.{sys.version_info.minor}",
        },
        check=True,
        capture_output=True,
        timeout=5,
    )
    for name in (
        "pip",
        "pip3",
        f"pip{sys.version_info.major}.{sys.version_info.minor}",
    ):
        result = subprocess.check_output(
            [str(environment / "bin" / name), "--version"],
            env=process_env,
            text=True,
            timeout=5,
        )
        assert result.startswith(f"pip {distribution.version} from {module}")
    assert before == {
        path.relative_to(module): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in module.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def test_ergo_cleanup_accepts_only_reviewed_removals():
    plan = "Purg gdb [15.0]\nPurg libgtest-dev [1.14]\nRemv pybind11-dev [2.11]\n"
    assert prune.validate_plan(plan, {"gdb", "libgtest-dev"}, {"gcc-13": "13"}) == {
        "gdb",
        "libgtest-dev",
        "pybind11-dev",
    }


@pytest.mark.parametrize(
    "plan,match",
    [
        ("Purg gdb [15]\nPurg libgdrapi [2.5.1]\n", "protected packages"),
        ("Purg gdb [15]\nPurg libpython3.12-dev [3.12]\n", "protected packages"),
        ("Purg gdb [15]\nPurg cuda-nvcc-13-0 [13]\n", "protected packages"),
        ("Purg gdb [15]\nPurg libdw1t64 [0.190]\n", "protected packages"),
        ("Purg gdb [15]\nPurg libelf1t64 [0.190]\n", "protected packages"),
        ("Purg gdb [15]\nPurg unknown-runtime-library [1]\n", "Unreviewed APT"),
        ("Purg gdb [15]\nInst replacement [1]\n", "install or upgrade"),
        ("Purg libgtest-dev [1.14]\n", "missing=.*gdb"),
    ],
)
def test_ergo_cleanup_rejects_unsafe_apt_plans(plan, match):
    protected = prune.protected_packages(
        {
            "libgdrapi": ("2.5.1", False),
            "libpython3.12-dev:arm64": ("3.12", False),
            "cuda-nvcc-13-0": ("13", False),
            "libdw1t64": ("0.190", False),
            "libelf1t64": ("0.190", False),
        }
    )
    with pytest.raises(ValueError, match=match):
        prune.validate_plan(plan, {"gdb"}, protected)


def test_ergo_cleanup_preserves_active_headers_not_obsolete_dev_metapackage():
    protected = prune.protected_packages(
        {
            "libpython3-dev": ("3.12", False),
            "libpython3.12-dev": ("3.12", False),
            "g++-13": ("13", False),
            "libc6:arm64": ("2.39", True),
            "libibverbs1": ("50", False),
        }
    )
    assert "libpython3-dev" not in protected
    assert set(protected) == {
        "libpython3.12-dev",
        "g++-13",
        "libc6:arm64",
        "libibverbs1",
    }


def test_ergo_cleanup_is_late_and_shipped_runtime_only():
    template = (
        Path(__file__).parents[1] / "templates/sglang_runtime.Dockerfile"
    ).read_text()
    cleanup = template.index("python3 /tmp/prune_runtime_packages.py --apply")
    assert template.rfind("apt-get install") < cleanup
    assert template.index("python3 /tmp/check_sglang_stack.py verify") > cleanup
    assert template.index('{% include "templates/compliance.Dockerfile" %}') > cleanup
    conditional = template[template.rfind("{% if", 0, cleanup) : cleanup]
    assert 'runtime_image_tag.startswith("ergo@sha256:")' in conditional
    assert 'target not in ("dev", "local-dev")' in conditional


def test_ergo_efa_cleanup_runs_after_the_efa_installer():
    template = (Path(__file__).parents[1] / "templates/aws.Dockerfile").read_text()
    cleanup = template.index("python3 /tmp/prune_runtime_packages.py --apply")
    assert template.index("./efa_installer.sh") < cleanup
    assert cleanup < template.index("USER dynamo")
    conditional = template[template.rfind("{% if", 0, cleanup) : cleanup]
    assert 'framework == "sglang"' in conditional
    assert 'target == "runtime"' in conditional
    assert 'runtime_image_tag.startswith("ergo@sha256:")' in conditional
