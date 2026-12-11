#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate attribution and enforce policy after the public SGLang overlay."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

SGLANG_REF = "48177212585eeaabca4db7e434c00a9c8a7ae604"
SGLANG_URL = "https://github.com/sgl-project/sglang"
SGLANG_LICENSE_SHA256 = (
    "1495e1e757ef4d0925a2350563cf5754bb23c51701a8ec4fb3c5cdcbedae6747"
)
TML_NOTICE_SHA256 = "a971b2fa4bd5a2552e1b272744c4812856f99b72692c25c544ab5f5bb6ccff75"
FLOOR = "cuda@0230b7f2"


@dataclass(frozen=True)
class RuntimePaths:
    legal: Path = Path("/legal")
    sglang: Path = Path("/opt/inkling-2-mini/sglang")
    venv: Path = Path("/opt/sglang")
    sdk: Path = Path("/opt/cuda134")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, env):
    subprocess.run(command, check=True, env=env, timeout=900)


def sglang_identity(sglang_ref, sglang):
    if sglang_ref != SGLANG_REF:
        raise ValueError("AAC approval covers only the pinned SGLang revision")
    if (sglang / "REVISION").read_text().strip() != sglang_ref:
        raise ValueError("SGLang REVISION does not match --sglang-ref")
    license_path = sglang / "LICENSE"
    if sha256(license_path) != SGLANG_LICENSE_SHA256:
        raise ValueError("SGLang LICENSE does not match the pinned source release")
    return license_path


def tml_notices(destination):
    dist = importlib.metadata.distribution("tml-renderers")
    if dist.version != "0.4.2":
        raise ValueError("the pinned SGLang requires tml-renderers 0.4.2")
    destination.mkdir(parents=True)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES.md"):
        files = [
            Path(dist.locate_file(f))
            for f in dist.files or ()
            if f.name == name and "/licenses/" in str(f)
        ]
        if len(files) != 1:
            raise ValueError(f"expected one installed TML {name}, found {files}")
        shutil.copyfile(files[0], destination / name)
    notice = destination / "THIRD_PARTY_LICENSES.md"
    if sha256(notice) != TML_NOTICE_SHA256:
        raise ValueError("TML third-party notice does not match the audited release")
    # Only the explicit MPL block is supplemented; this is not a Cargo graph.
    block = notice.read_text().split("### Mozilla Public License 2.0\n", 1)[1]
    block = block.split("```", 1)[0]
    crates = re.findall(r"^- `([a-z0-9_-]+) ([0-9][^` ]*)`$", block, re.MULTILINE)
    if len(crates) != 13 or any(version != "0.5.4" for _, version in crates):
        raise ValueError("unexpected TML-declared MPL dependency inventory")
    sbom = destination / "tml-declared-mpl.cdx.json"
    sbom.write_text(
        json.dumps(
            {
                "bomFormat": "CycloneDX",
                "specVersion": "1.5",
                "version": 1,
                "metadata": {
                    "properties": [
                        {
                            "name": "nvidia:evidence",
                            "value": "Hash-pinned TML notice; not a verified Cargo graph or active-codec proof",
                        }
                    ]
                },
                "components": [
                    {
                        "type": "library",
                        "name": name,
                        "version": version,
                        "purl": f"pkg:cargo/{name}@{version}",
                        "licenses": [{"license": {"id": "MPL-2.0"}}],
                    }
                    for name, version in crates
                ],
            },
            indent=2,
        )
        + "\n"
    )
    return sbom


def shipped_inventory(path):
    """Reject discovery-only scans and scans missing the known copied binaries."""
    scan = json.loads(path.read_text())
    config = scan.get("descriptor", {}).get("configuration", {})
    if (
        config.get("licenses", {}).get("include-content") != "all"
        or config.get("packages", {}).get("golang", {}).get("search-remote-licenses")
        is not True
    ):
        raise ValueError(
            "native Syft input requires remote Go licenses and full license contents"
        )
    artifacts = scan["artifacts"]
    paths = {
        kind: {
            str(loc["path"]).lstrip("/")
            for a in artifacts
            if a["type"] == kind
            for loc in a.get("locations", [])
        }
        for kind in ("go-module", "rust-crate")
    }
    if not {"usr/local/bin/uv", "usr/local/bin/uvx"} <= paths["rust-crate"]:
        raise ValueError("native Syft inventory is missing uv/uvx binary dependencies")
    if (
        not {
            "usr/bin/nats-server",
            *(f"usr/local/bin/etcd/{n}" for n in ("etcd", "etcdctl", "etcdutl")),
        }
        <= paths["go-module"]
    ):
        raise ValueError(
            "native Syft inventory is missing copied Go binary dependencies"
        )
    return {
        "sha256": sha256(path),
        "artifacts": len(artifacts),
        "go_components": len(
            {
                (a["name"], a.get("version"))
                for a in artifacts
                if a["type"] == "go-module"
            }
        ),
        "uv_binary_crates": len(
            {
                (a["name"], a.get("version"))
                for a in artifacts
                if a["type"] == "rust-crate"
                and any(
                    str(loc["path"]).lstrip("/")
                    in {"usr/local/bin/uv", "usr/local/bin/uvx"}
                    for loc in a.get("locations", [])
                )
            }
        ),
    }


def finalize(
    compliance_root,
    arch,
    sglang_ref,
    patches_dir=None,
    paths=RuntimePaths(),
    *,
    shipped_sbom,
):
    license_path = sglang_identity(sglang_ref, paths.sglang)
    discovery = shipped_inventory(shipped_sbom)
    baseline = compliance_root / "base_sboms" / f"{FLOOR}-{arch}.cdx.json"
    if not baseline.is_file():
        raise ValueError(
            f"verified architecture-specific CUDA baseline is missing: {baseline}"
        )
    with (paths.legal / "osrb-deps.csv").open() as handle:
        inherited = list(csv.DictReader(handle))
    native = [r for r in inherited if r["ecosystem"] == "native"]
    ffmpeg = [r for r in native if r["name"] == "ffmpeg"]
    if len(ffmpeg) != 1:
        raise ValueError("inherited native inventory must identify exactly one FFmpeg")
    version = subprocess.check_output(
        ["/usr/local/bin/ffmpeg", "-version"], text=True, timeout=30
    ).split()[2]
    if version != "9.0.2":
        raise ValueError(f"expected patched FFmpeg 9.0.2, found {version}")
    ffmpeg[0]["version"] = version
    # PyNvVideoCodec bundles its own FFmpeg 9.0.1 libs (site-packages/PyNvVideoCodec/
    # libav*.so, waived by the codec policy as demux-only). The inherited FFmpeg entry is
    # now 9.0.2 (the restricted rebuild), so attribute the retained 9.0.1 libs explicitly
    # or the shipped-provenance gate flags them as unresolved.
    native.append({**ffmpeg[0], "version": "9.0.1"})
    sdk_paths = [paths.sdk / name for name in ("dev", "nvcc", "nvvm")]
    if arch == "arm64" and not all(p.is_dir() for p in sdk_paths):
        raise ValueError("ARM64 attribution requires all three custom CUDA SDK roots")
    if patches_dir is not None and not patches_dir.is_dir():
        raise ValueError(f"patch source directory is missing: {patches_dir}")
    # Preserve the SGLang PYTHONPATH while making the existing compliance CLI importable.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(compliance_root.parent) + ":" + env.get("PYTHONPATH", "")
    policy = compliance_root / "policy/licenses.toml"
    with tempfile.TemporaryDirectory(
        prefix=".inkling-2-mini-legal-", dir=paths.legal.parent
    ) as temporary:
        work = Path(temporary)
        generated = work / "generated"
        generated.mkdir()
        vendor = generated / "vendor"
        sbom = tml_notices(vendor / "tml-renderers-0.4.2")
        source = vendor / "inkling-2-mini-sglang-runtime"
        source.mkdir()
        shutil.copyfile(license_path, source / "LICENSE")
        shutil.copyfile(paths.sglang / "REVISION", source / "REVISION")
        if patches_dir is not None:
            shutil.copytree(patches_dir, source / "patches")
        manifest = {
            "packages": [
                {
                    "name": r["name"],
                    "version": r["version"],
                    "license": r["spdx"],
                    "source": r["source_url"],
                    "images": ["sglang-runtime"],
                }
                for r in native
            ]
            + [
                {
                    "name": "inkling-2-mini-sglang-runtime",
                    "version": sglang_ref,
                    "license": "Apache-2.0",
                    "source": f"{SGLANG_URL}/tree/{sglang_ref}",
                    "license_text_path": str(license_path),
                    "images": ["sglang-runtime"],
                }
            ]
        }
        native_yaml = work / "native-packages.json"
        native_yaml.write_text(json.dumps(manifest))  # JSON is valid YAML input.
        command = [
            sys.executable,
            "-m",
            "compliance.generators",
            "--ecosystem",
            "rust,python,dpkg,native",
            "--venv",
            str(paths.venv),
            "--output-dir",
            str(generated),
            "--policy",
            str(policy),
            "--subtract-sbom",
            str(baseline),
            "--native-yaml",
            str(native_yaml),
            "--native-image",
            "sglang-runtime",
            "--rust-sbom",
            str(sbom),
            "--shipped-sbom",
            str(shipped_sbom),
            "--shipped-root",
            "/",
            "--supplemental-sources",
            str(generated / "source-archives"),
        ]
        for target in sdk_paths:
            if target.is_dir():
                command.extend(["--site-packages", str(target)])
        run(command, env)
        evidence = json.loads((generated / "shipped-provenance.json").read_text())
        unresolved = [
            r
            for r in evidence
            if not r.get("locations") or not r["component"].get("source_url")
        ]
        if unresolved:
            # Name the offenders: the temporary evidence tree is discarded with the
            # failed build layer, so the message is the only record of what to fix.
            listed = "; ".join(
                "{} {} [{}] at {}".format(
                    r["component"].get("name"),
                    r["component"].get("version"),
                    r.get("cataloger"),
                    ", ".join(
                        str(loc.get("path")) for loc in (r.get("locations") or [])[:3]
                    )
                    or "no location",
                )
                for r in unresolved[:25]
            )
            more = len(unresolved) - 25
            raise ValueError(
                "supplemental inventory has unresolved source provenance: "
                f"{len(unresolved)} component(s): {listed}"
                + (f"; and {more} more" if more > 0 else "")
            )
        run(
            [
                sys.executable,
                "-m",
                "compliance.policy.validate",
                "--policy",
                str(policy),
                "--input",
                str(generated / "osrb-deps.csv"),
            ],
            env,
        )
        run(
            [
                sys.executable,
                "-m",
                "compliance.scan_codecs",
                "--root",
                "/",
                "--policy",
                str(compliance_root / "policy/codec_policy.yaml"),
                "--sbom",
                str(generated / "osrb.cdx.json"),
                "--image",
                f"inkling-2-mini-sglang-{arch}",
                "--fail-on-findings",
            ],
            env,
        )
        ownership = generated / "baseline"
        ownership.mkdir()
        shutil.copyfile(baseline, ownership / baseline.name)
        coverage = {
            "sglang_ref": sglang_ref,
            "sglang_url": SGLANG_URL,
            "sglang_license_sha256": sha256(license_path),
            "baseline": baseline.name,
            "baseline_sha256": sha256(baseline),
            "baseline_scope": "Verified clean CUDA floor; first 15 layer and diff-ID prefixes verified independently for this release",
            "aac_approval": "AAC is approved only for this pinned Inkling 2 Mini SGLang container; H.264/H.265 software codec and GPL/nonfree FFmpeg restrictions remain",
            "tml_evidence": "TML-declared MPL inventory from hash-pinned notice; no verified Cargo feature graph or active-codec claim",
            "shipped_inventory": {
                **discovery,
                "supplemental_components": len(evidence),
                "license_policy": "passed",
            },
            "coverage_limits": "Shipped-file discovery is not an execution claim. Source declarations do not establish binary linkage; TML's supplemental MPL inventory remains TML-declared rather than a verified Cargo graph.",
            "sdk_roots": [str(p) for p in sdk_paths if p.is_dir()],
            "patches": {
                str(p.relative_to(patches_dir)): sha256(p)
                for p in patches_dir.rglob("*")
                if p.is_file()
            }
            if patches_dir
            else {},
        }
        (generated / "inkling-2-mini-provenance.json").write_text(
            json.dumps(coverage, indent=2) + "\n"
        )
        (generated / "native-packages.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        for item in generated.iterdir():
            target = paths.legal / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copyfile(item, target)
    print(
        f"Inkling 2 Mini {arch}: regenerated attribution and license/codec gates passed; see /legal/inkling-2-mini-provenance.json for coverage limits"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compliance-root", type=Path, required=True)
    parser.add_argument("--arch", choices=("amd64", "arm64"), required=True)
    parser.add_argument("--sglang-ref", required=True)
    parser.add_argument("--patches-dir", type=Path)
    parser.add_argument("--shipped-sbom", type=Path, required=True)
    args = parser.parse_args(argv)
    finalize(
        args.compliance_root,
        args.arch,
        args.sglang_ref,
        args.patches_dir,
        shipped_sbom=args.shipped_sbom,
    )


if __name__ == "__main__":
    main()
