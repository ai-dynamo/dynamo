# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Published dependency preservation, without importing an inference engine."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from container import check_sglang_stack as stack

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
