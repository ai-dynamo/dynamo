# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finalization must preserve provenance and fail before replacing legal output."""

import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from compliance import overrides, shipped
from compliance.generators.__main__ import main as generate
from compliance.policy.validate import main as validate

pytestmark = [pytest.mark.pre_merge, pytest.mark.gpu_0, pytest.mark.unit]
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def finalizer(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "inkling_2_mini_finalize",
        ROOT / "container/inkling-2-mini-rt/finalize_compliance.py",
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime(tmp_path, monkeypatch, finalizer):
    paths = finalizer.RuntimePaths(
        legal=tmp_path / "legal",
        sglang=tmp_path / "sglang",
        venv=tmp_path / "venv",
        sdk=tmp_path / "sdk",
    )
    paths.legal.mkdir()
    paths.sglang.mkdir()
    (paths.sglang / "REVISION").write_text(finalizer.SGLANG_REF + "\n")
    license_text = b"Apache License fixture"
    (paths.sglang / "LICENSE").write_bytes(license_text)
    monkeypatch.setattr(
        finalizer, "SGLANG_LICENSE_SHA256", hashlib.sha256(license_text).hexdigest()
    )
    fields = ["ecosystem", "name", "version", "spdx", "source_url", "notes"]
    with (paths.legal / "osrb-deps.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerow(
            [
                "native",
                "ffmpeg",
                "9.0.1",
                "LGPL-2.1-or-later",
                "https://ffmpeg.org/",
                "",
            ]
        )
        writer.writerow(
            [
                "native",
                "libvpx",
                "v1.14.1",
                "BSD-3-Clause",
                "https://example.test/vpx",
                "",
            ]
        )
    (paths.legal / "NOTICES-Go.txt").write_text("existing coverage, not regenerated")
    compliance = tmp_path / "compliance"
    (compliance / "base_sboms").mkdir(parents=True)
    for arch in ("amd64", "arm64"):
        (compliance / "base_sboms" / f"cuda@0230b7f2-{arch}.cdx.json").write_text("{}")
    for name in ("dev", "nvcc", "nvvm"):
        (paths.sdk / name).mkdir(parents=True)
    dist = tmp_path / "site/tml_renderers-0.4.2.dist-info"
    (dist / "licenses").mkdir(parents=True)
    (dist / "METADATA").write_text("Name: tml-renderers\nVersion: 0.4.2\n")
    declared = (
        "### Mozilla Public License 2.0\nUsed by:\n"
        + "".join(f"- `symphonia-test-{i} 0.5.4`\n" for i in range(13))
        + "```text\nMPL text\n```\n"
    )
    for name, data in (
        ("LICENSE", "TML license"),
        ("NOTICE", "TML notice"),
        ("THIRD_PARTY_LICENSES.md", declared),
    ):
        (dist / "licenses" / name).write_text(data)
    (dist / "RECORD").write_text(
        "".join(
            f"{dist.name}/licenses/{name},,\n"
            for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md")
        )
    )
    installed = importlib.metadata.Distribution.at(dist)
    monkeypatch.setattr(
        finalizer.importlib.metadata, "distribution", lambda name: installed
    )
    monkeypatch.setattr(
        finalizer, "TML_NOTICE_SHA256", hashlib.sha256(declared.encode()).hexdigest()
    )
    monkeypatch.setattr(
        finalizer.subprocess,
        "check_output",
        lambda *a, **kw: "ffmpeg version 9.0.2 Copyright\n",
    )
    patches = tmp_path / "patches"
    patches.mkdir()
    (patches / "sglang.diff").write_text("SGLang source modification")
    scan = tmp_path / "shipped.syft.json"
    scan.write_text(
        json.dumps(
            {
                "descriptor": {
                    "configuration": {
                        "licenses": {"include-content": "all"},
                        "packages": {"golang": {"search-remote-licenses": True}},
                    }
                },
                "artifacts": [
                    {
                        "type": "go-module",
                        "name": "example.test/module",
                        "version": "v1.0.0",
                        "locations": [
                            {"path": p}
                            for p in (
                                "usr/bin/nats-server",
                                "usr/local/bin/etcd/etcd",
                                "usr/local/bin/etcd/etcdctl",
                                "usr/local/bin/etcd/etcdutl",
                            )
                        ],
                    },
                    {
                        "type": "rust-crate",
                        "name": "uv",
                        "version": "0.13.5",
                        "locations": [
                            {"path": "usr/local/bin/uv"},
                            {"path": "usr/local/bin/uvx"},
                        ],
                    },
                ],
            }
        )
    )
    return SimpleNamespace(
        paths=paths, compliance=compliance, patches=patches, dist=dist, shipped=scan
    )


def generated_output(command):
    output = Path(command[command.index("--output-dir") + 1])
    (output / "osrb-deps.csv").write_text(
        "ecosystem,name,version,spdx,source_url,notes\n"
    )
    (output / "osrb.cdx.json").write_text('{"bomFormat":"CycloneDX","components":[]}')
    (output / "NOTICES-Native.txt").write_text("regenerated native notices")
    (output / "NOTICES-Go.txt").write_text("resolved current Go notices")
    (output / "shipped-provenance.json").write_text(
        json.dumps(
            [
                {
                    "locations": [{"path": "usr/bin/nats-server"}],
                    "component": {
                        "ecosystem": "go",
                        "source_url": "pkg:golang/example.test/module@v1.0.0",
                    },
                },
            ]
        )
    )


@pytest.mark.parametrize("arch", ["amd64", "arm64"])
def test_scoped_inputs_and_sglang_overlay_attribution(
    finalizer, runtime, monkeypatch, arch
):
    if arch == "amd64":
        for target in runtime.paths.sdk.iterdir():
            target.rmdir()
    calls = []
    captured = {}

    def run(command, env):
        calls.append(command)
        if command[2] == "compliance.generators":
            captured["manifest"] = json.loads(
                Path(command[command.index("--native-yaml") + 1]).read_text()
            )
            generated_output(command)

    monkeypatch.setattr(finalizer, "run", run)
    finalizer.finalize(
        runtime.compliance,
        arch,
        finalizer.SGLANG_REF,
        runtime.patches,
        runtime.paths,
        shipped_sbom=runtime.shipped,
    )
    generator = calls[0]
    assert generator[generator.index("--subtract-sbom") + 1].endswith(
        f"cuda@0230b7f2-{arch}.cdx.json"
    )
    assert [
        generator[i + 1]
        for i, token in enumerate(generator)
        if token == "--site-packages"
    ] == (
        [str(runtime.paths.sdk / n) for n in ("dev", "nvcc", "nvvm")]
        if arch == "arm64"
        else []
    )
    entries = captured["manifest"]["packages"]
    assert next(e for e in entries if e["name"] == "ffmpeg")["version"] == "9.0.2"
    sglang = next(e for e in entries if e["name"] == "inkling-2-mini-sglang-runtime")
    assert sglang["version"] == finalizer.SGLANG_REF
    assert (
        sglang["source"]
        == "https://github.com/sgl-project/sglang/tree/" + finalizer.SGLANG_REF
    )
    assert sglang["license_text_path"] == str(runtime.paths.sglang / "LICENSE")
    assert [c[2] for c in calls] == [
        "compliance.generators",
        "compliance.policy.validate",
        "compliance.scan_codecs",
    ]
    assert "--fail-on-findings" in calls[-1]
    assert generator[generator.index("--shipped-sbom") + 1] == str(runtime.shipped)
    assert generator[generator.index("--shipped-root") + 1] == "/"
    assert generator[generator.index("--supplemental-sources") + 1].endswith(
        "generated/source-archives"
    )
    provenance = json.loads(
        (runtime.paths.legal / "inkling-2-mini-provenance.json").read_text()
    )
    assert "pinned Inkling 2 Mini SGLang container" in provenance["aac_approval"]
    assert provenance["sglang_ref"] == finalizer.SGLANG_REF
    assert provenance["sglang_url"] == "https://github.com/sgl-project/sglang"
    assert provenance["shipped_inventory"]["license_policy"] == "passed"
    assert provenance["shipped_inventory"]["uv_binary_crates"] == 1
    assert (
        runtime.paths.legal / "NOTICES-Go.txt"
    ).read_text() == "resolved current Go notices"
    assert (
        runtime.paths.legal / "vendor/inkling-2-mini-sglang-runtime/patches/sglang.diff"
    ).read_text() == "SGLang source modification"
    assert (
        json.loads(
            (
                runtime.paths.legal
                / "vendor/tml-renderers-0.4.2/tml-declared-mpl.cdx.json"
            ).read_text()
        )["components"][0]["version"]
        == "0.5.4"
    )


@pytest.mark.parametrize(
    "stage",
    ["compliance.generators", "compliance.policy.validate", "compliance.scan_codecs"],
)
def test_a_failed_gate_does_not_replace_existing_legal(
    finalizer, runtime, monkeypatch, stage
):
    old = (runtime.paths.legal / "osrb-deps.csv").read_bytes()
    calls = []

    def run(command, env):
        calls.append(command[2])
        if command[2] == stage:
            raise subprocess.CalledProcessError(17, command)
        if command[2] == "compliance.generators":
            generated_output(command)

    monkeypatch.setattr(finalizer, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        finalizer.finalize(
            runtime.compliance,
            "amd64",
            finalizer.SGLANG_REF,
            paths=runtime.paths,
            shipped_sbom=runtime.shipped,
        )
    assert calls[-1] == stage
    assert (runtime.paths.legal / "osrb-deps.csv").read_bytes() == old
    assert not (runtime.paths.legal / "vendor").exists()


def test_unpinned_sglang_ref_is_rejected(finalizer, runtime):
    with pytest.raises(ValueError, match="pinned SGLang revision"):
        finalizer.finalize(
            runtime.compliance,
            "amd64",
            "0" * 40,
            paths=runtime.paths,
            shipped_sbom=runtime.shipped,
        )
    assert not (runtime.paths.legal / "vendor").exists()


def test_real_child_process_failure_is_propagated(finalizer):
    with pytest.raises(subprocess.CalledProcessError) as error:
        finalizer.run([sys.executable, "-c", "raise SystemExit(19)"], dict(os.environ))
    assert error.value.returncode == 19


@pytest.mark.parametrize("target", ["revision", "license", "notice", "sdk"])
def test_unverified_inputs_fail_closed(finalizer, runtime, target):
    if target == "revision":
        (runtime.paths.sglang / "REVISION").write_text("0" * 40)
    elif target == "license":
        (runtime.paths.sglang / "LICENSE").write_text("different grant")
    elif target == "notice":
        (runtime.dist / "licenses/THIRD_PARTY_LICENSES.md").write_text("changed notice")
    else:
        (runtime.paths.sdk / "nvvm").rmdir()
    with pytest.raises(ValueError):
        finalizer.finalize(
            runtime.compliance,
            "arm64",
            finalizer.SGLANG_REF,
            paths=runtime.paths,
            shipped_sbom=runtime.shipped,
        )


def test_discovery_only_or_partial_syft_cannot_claim_closure(finalizer, runtime):
    scan = json.loads(runtime.shipped.read_text())
    scan["descriptor"]["configuration"]["packages"]["golang"][
        "search-remote-licenses"
    ] = False
    runtime.shipped.write_text(json.dumps(scan))
    with pytest.raises(ValueError, match="remote Go licenses"):
        finalizer.shipped_inventory(runtime.shipped)
    scan["descriptor"]["configuration"]["packages"]["golang"][
        "search-remote-licenses"
    ] = True
    scan["artifacts"].pop()
    runtime.shipped.write_text(json.dumps(scan))
    with pytest.raises(ValueError, match="uv/uvx"):
        finalizer.shipped_inventory(runtime.shipped)


def test_unresolved_source_provenance_does_not_replace_legal(
    finalizer, runtime, monkeypatch
):
    old = (runtime.paths.legal / "osrb-deps.csv").read_bytes()

    def run(command, env):
        generated_output(command)
        output = Path(command[command.index("--output-dir") + 1])
        (output / "shipped-provenance.json").write_text(
            json.dumps(
                [
                    {
                        "locations": [{"path": "usr/local/bin/uv"}],
                        "component": {"source_url": None},
                    }
                ]
            )
        )

    monkeypatch.setattr(finalizer, "run", run)
    with pytest.raises(ValueError, match="unresolved source provenance"):
        finalizer.finalize(
            runtime.compliance,
            "amd64",
            finalizer.SGLANG_REF,
            paths=runtime.paths,
            shipped_sbom=runtime.shipped,
        )
    assert (runtime.paths.legal / "osrb-deps.csv").read_bytes() == old


def test_generators_without_shipped_flag_keep_existing_path(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("default generation must not invoke shipped discovery")

    monkeypatch.setattr(shipped, "supplement", unexpected)
    native = tmp_path / "native.json"
    native.write_text('{"packages":[]}')
    output = tmp_path / "legal"
    assert (
        generate(
            [
                "--ecosystem",
                "native",
                "--native-yaml",
                str(native),
                "--native-image",
                "fixture",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    assert not (output / "shipped-provenance.json").exists()


def test_existing_resolver_generates_go_uv_and_registry_source_evidence(
    tmp_path, monkeypatch
):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, data in {
            "Cargo.toml": '[package]\nname="test-upstream"\nversion="2.3.4"\nlicense="MPL-2.0"\n',
            "LICENSE": "Mozilla Public License Version 2.0: upstream fixture notice",
        }.items():
            body = data.encode()
            info = tarfile.TarInfo("test-upstream-2.3.4/" + name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    payload = archive.getvalue()
    checksum = hashlib.sha256(payload).hexdigest()

    def read_url(url):
        if url == "https://index.crates.io/te/st/test-upstream":
            return json.dumps({"vers": "2.3.4", "cksum": checksum}).encode()
        assert (
            url
            == "https://static.crates.io/crates/test-upstream/test-upstream-2.3.4.crate"
        )
        return payload

    monkeypatch.setattr(shipped, "_read_url", read_url)
    overrides.reset_caches()
    scan = tmp_path / "native.syft.json"
    artifacts = [
        {
            "id": "go",
            "type": "go-module",
            "name": "example.test/module",
            "version": "v1.0.0",
            "foundBy": "go-module-binary-cataloger",
            "purl": "pkg:golang/example.test/module@v1.0.0",
            "locations": [{"path": "usr/bin/nats-server"}],
            "licenses": [
                {
                    "spdxExpression": "MIT",
                    "contents": "Actual upstream Go notice",
                    "urls": ["https://example.test/LICENSE"],
                }
            ],
        },
        {
            "id": "uv",
            "type": "rust-crate",
            "name": "uv-audit-operations",
            "version": "0.0.97",
            "foundBy": "cargo-auditable-binary-cataloger",
            "purl": "pkg:cargo/uv-audit-operations@0.0.97",
            "locations": [{"path": "usr/local/bin/uv"}],
            "metadata": {"source": "local"},
        },
        {
            "id": "crate",
            "type": "rust-crate",
            "name": "test-upstream",
            "version": "2.3.4",
            "foundBy": "cargo-auditable-binary-cataloger",
            "purl": "pkg:cargo/test-upstream@2.3.4",
            "locations": [{"path": "usr/local/bin/uv"}],
            "metadata": {"source": "crates.io", "checksum": checksum},
        },
    ]
    scan.write_text(json.dumps({"artifacts": artifacts}))
    native = tmp_path / "native.json"
    native.write_text('{"packages":[]}')
    output = tmp_path / "legal"
    policy = ROOT / "container/compliance/policy/licenses.toml"
    args = [
        "--ecosystem",
        "native",
        "--native-yaml",
        str(native),
        "--native-image",
        "fixture",
        "--output-dir",
        str(output),
        "--shipped-sbom",
        str(scan),
        "--shipped-root",
        str(tmp_path),
        "--registry-cache",
        str(tmp_path / "cache"),
        "--policy",
        str(policy),
    ]
    assert generate(args) == 0
    assert "Actual upstream Go notice" in (output / "NOTICES-Go.txt").read_text()
    assert "Astral" in (output / "NOTICES-Rust.txt").read_text()
    assert (
        output / "source-archives/test-upstream-2.3.4.crate"
    ).read_bytes() == payload
    provenance = json.loads((output / "shipped-provenance.json").read_text())
    assert (
        next(r for r in provenance if r["artifact_id"] == "crate")["source_sha256"]
        == checksum
    )
    assert (
        validate(["--policy", str(policy), "--input", str(output / "osrb-deps.csv")])
        == 0
    )
    artifacts[1]["name"] = "uv-never-reviewed"
    artifacts[1]["purl"] = "pkg:cargo/uv-never-reviewed@0.0.97"
    scan.write_text(json.dumps({"artifacts": artifacts}))
    assert generate(args) == 0
    assert (
        validate(["--policy", str(policy), "--input", str(output / "osrb-deps.csv")])
        == 1
    )
