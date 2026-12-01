# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact installed source identities and baseline ownership for source archival."""

from __future__ import annotations

import contextlib
import json
import subprocess
from pathlib import Path

import pytest
from compliance import collect_sources

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def _commands(
    monkeypatch: pytest.MonkeyPatch,
    listing: str,
    failed_sources: tuple[str, ...] = (),
) -> tuple[list[list[str]], list[str]]:
    queries: list[list[str]] = []
    fetches: list[str] = []

    def run(command, **kwargs):  # noqa: ANN001 - subprocess.run fixture
        if command[0] == "dpkg-query":
            queries.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=listing, stderr="")
        assert command[:4] == ["apt-get", "source", "--only-source", "--download-only"]
        source = command[-1]
        fetches.append(source)
        if source in failed_sources:
            raise subprocess.CalledProcessError(100, command, stderr=b"Unavailable")
        (kwargs["cwd"] / (source + ".dsc")).write_text(source)
        return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(collect_sources.subprocess, "run", run)
    monkeypatch.setattr(collect_sources, "_deb_src_enabled", contextlib.nullcontext)
    return queries, fetches


def _report(output_dir: Path) -> dict:
    return json.loads((output_dir / "source-collection.json").read_text())


def test_fetches_source_name_and_version_from_the_selected_dpkg_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    queries, fetches = _commands(
        monkeypatch, "at-spi2-common\t2.52.0-1build1\tat-spi2-core\t2.52.0-1build1\n"
    )
    root = tmp_path / "runtime-root"
    output = tmp_path / "sources"

    assert collect_sources.collect_dpkg_sources(None, output, root) == 1

    assert f"--admindir={root / 'var/lib/dpkg'}" in queries[0]
    assert "${source:Package}" in queries[0][-1]
    assert "${source:Version}" in queries[0][-1]
    assert fetches == ["at-spi2-core=2.52.0-1build1"]
    assert _report(output)["fetched"][0]["binaries"] == [
        {"name": "at-spi2-common", "version": "2.52.0-1build1"}
    ]


def test_deduplicates_sources_and_preserves_binnmu_source_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, fetches = _commands(
        monkeypatch,
        "libexample1\t1.4-2+b1\texample\t1.4-2\n"
        "libexample-dev\t1.4-2+b2\texample\t1.4-2\n",
    )

    assert collect_sources.collect_dpkg_sources(None, tmp_path) == 1

    assert fetches == ["example=1.4-2"]
    assert len(_report(tmp_path)["fetched"][0]["binaries"]) == 2


def test_different_versions_of_one_source_are_fetched_separately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, fetches = _commands(
        monkeypatch,
        "old-binary\t1-1+b1\tshared-source\t1-1\nnew-binary\t2-1\tshared-source\t2-1\n",
    )

    assert collect_sources.collect_dpkg_sources(None, tmp_path) == 2
    assert fetches == ["shared-source=1-1", "shared-source=2-1"]


def test_only_unchanged_binary_versions_are_subtracted_from_the_baseline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, fetches = _commands(
        monkeypatch,
        "unchanged\t1-1\tunchanged-src\t1-1\n"
        "upgraded\t2-1+b1\tupgraded-src\t2-1\n"
        "new\t3-1\tnew-src\t3-1\n",
    )
    baseline = tmp_path / "baseline.cdx.json"
    baseline.write_text(
        json.dumps(
            {
                "components": [
                    {
                        "name": "unchanged",
                        "version": "1-1",
                        "purl": "pkg:deb/ubuntu/unchanged@1-1",
                    },
                    {
                        "name": "upgraded",
                        "version": "1-1",
                        "purl": "pkg:deb/ubuntu/upgraded@1-1",
                    },
                    {"name": "new", "version": "3-1", "purl": "pkg:pypi/new@3-1"},
                ]
            }
        )
    )

    assert collect_sources.collect_dpkg_sources(baseline, tmp_path / "sources") == 2

    assert fetches == ["new-src=3-1", "upgraded-src=2-1"]


@pytest.mark.parametrize("source_fields", ["\t", "known-source\t", "\t1"])
def test_missing_source_metadata_is_recorded_without_guessing_or_fetching(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    source_fields: str,
) -> None:
    _, fetches = _commands(monkeypatch, f"custom-vendor-binary\t99\t{source_fields}\n")

    def unexpected_apt_configuration():
        raise AssertionError("There is no source identity to fetch")

    monkeypatch.setattr(
        collect_sources, "_deb_src_enabled", unexpected_apt_configuration
    )

    assert collect_sources.collect_dpkg_sources(None, tmp_path) == 0

    assert fetches == []
    report = _report(tmp_path)
    assert report["fetched"] == []
    assert report["unresolved"] == [
        {
            "binary": {"name": "custom-vendor-binary", "version": "99"},
            "reason": "installed source name/version unavailable",
        }
    ]
    assert "not presumed proprietary" in caplog.text


def test_failed_exact_version_is_unresolved_while_other_sources_are_collected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, fetches = _commands(
        monkeypatch,
        "binary-a\t1\tsource-a\t1\nbinary-b\t2\tsource-b\t2\n",
        failed_sources=("source-a=1",),
    )

    assert collect_sources.collect_dpkg_sources(None, tmp_path) == 1

    assert fetches == ["source-a=1", "source-b=2"]
    report = _report(tmp_path)
    assert [entry["source_package"] for entry in report["fetched"]] == ["source-b"]
    assert report["unresolved"][0]["source_version"] == "1"
    assert report["unresolved"][0]["exit_code"] == 100


@pytest.mark.parametrize(
    "query_error", [FileNotFoundError, subprocess.CalledProcessError]
)
def test_query_failure_is_explicit_not_a_successful_collection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, query_error: type[Exception]
) -> None:
    def run(command, **kwargs):  # noqa: ANN001 - subprocess.run fixture
        if query_error is FileNotFoundError:
            raise FileNotFoundError("dpkg-query")
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(collect_sources.subprocess, "run", run)

    assert collect_sources.collect_dpkg_sources(None, tmp_path) == 0
    assert _report(tmp_path)["fetched"] == []
    assert _report(tmp_path)["unresolved"][0]["reason"] == "dpkg-query failed"


def test_all_baseline_packages_avoid_apt_and_record_no_fetches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, fetches = _commands(monkeypatch, "base\t1\tbase\t1\n")
    baseline = tmp_path / "baseline.cdx.json"
    baseline.write_text(
        json.dumps(
            {"components": [{"name": "base", "version": "1", "purl": "pkg:deb/base@1"}]}
        )
    )

    def unexpected_apt_configuration():
        raise AssertionError("Unchanged baseline packages need no fetch")

    monkeypatch.setattr(
        collect_sources, "_deb_src_enabled", unexpected_apt_configuration
    )

    assert collect_sources.collect_dpkg_sources(baseline, tmp_path / "sources") == 0
    assert fetches == []
    assert _report(tmp_path / "sources") == {"fetched": [], "unresolved": []}
