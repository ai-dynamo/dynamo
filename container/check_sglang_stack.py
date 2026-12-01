#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Ergo features and preserve the published SGLang dependency stack."""

import argparse
import hashlib
import json
import os
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_roots(name: str) -> list[Path]:
    spec = find_spec(name)
    if spec is None:
        raise ValueError(f"Missing published SGLang module: {name}")
    if spec.submodule_search_locations:
        return [Path(root) for root in spec.submodule_search_locations]
    if spec.origin:
        return [Path(spec.origin).parent]
    raise ValueError(f"No source location for published SGLang module: {name}")


def check_ergo_features(source_revision: str) -> dict:
    """Check the adapter files Dynamo uses without importing serving or CUDA."""
    actual_revision = os.environ.get("SGLANG_BUILD_COMMIT")
    if actual_revision != source_revision:
        raise ValueError(
            f"Expected SGLANG_BUILD_COMMIT={source_revision}, got {actual_revision}"
        )
    roots = _module_roots("sglang")
    required = (
        "srt/tokenizer/ergo_tokenizer.py",
        "srt/entrypoints/openai/chat_encoding.py",
        "srt/entrypoints/openai/chat_encoding_adapters.py",
        "srt/entrypoints/openai/encoding_ergo.py",
    )
    features = {}
    for relative in required:
        matches = [root / relative for root in roots if (root / relative).is_file()]
        if not matches:
            raise ValueError(f"Published SGLang is missing Ergo support: {relative}")
        features[relative] = [_sha256(path) for path in matches]

    # The published config provides the source revision. Some image layouts also
    # carry the overlay receipt; check it when present without requiring a path
    # that is not part of SGLang's package API.
    receipts = {}
    for root in roots:
        marker = root.parent.parent / "SOURCE_COMMIT"
        if marker.is_file():
            actual = marker.read_text().strip()
            if actual != source_revision:
                raise ValueError(f"SGLang source receipt disagrees: {marker}: {actual}")
            receipts[str(marker)] = actual
    return {
        "revision": actual_revision,
        "features": features,
        "source_receipts": receipts,
    }


def identity(source_revision: str) -> dict:
    result = {
        "ergo": check_ergo_features(source_revision),
        "distributions": {},
        "modules": {},
    }
    # Compare the actual published versions and metadata, rather than replacing
    # the public image's dependency solution with the former private image pins.
    required = ("sglang", "flashinfer-python", "xgrammar", "torch", "triton")
    optional = (
        "sgl-deep-gemm",
        "sglang-kernel",
        "sgl-kernel",
        "flashinfer-cubin",
        "flashinfer-jit-cache",
        "nixl",
        "nixl-cu13",
    )
    for name in (*required, *optional):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            if name in required:
                raise
            result["distributions"][name] = None
            continue
        result["distributions"][name] = {
            "version": dist.version,
            "direct_url": dist.read_text("direct_url.json"),
            "record_sha256": hashlib.sha256(
                (dist.read_text("RECORD") or "").encode()
            ).hexdigest(),
        }

    # Editable source overlays can change code without refreshing wheel RECORD.
    # Hash their source/native files too, while avoiding Torch's much larger tree.
    for module in (
        "sglang",
        "flashinfer",
        "deep_gemm",
        "xgrammar",
        "sgl_kernel",
        "nixl",
    ):
        if module in ("sgl_kernel", "nixl") and find_spec(module) is None:
            result["modules"][module] = None
            continue
        if module == "nixl" and all(
            result["distributions"][name] is None for name in ("nixl", "nixl-cu13")
        ):
            raise ValueError(
                "NIXL module has neither nixl nor nixl-cu13 distribution metadata"
            )
        files = set()
        for root in _module_roots(module):
            files.update(
                path
                for path in root.rglob("*")
                if path.is_file()
                and (path.suffix in (".py", ".so") or ".so." in path.name)
                and "__pycache__" not in path.parts
            )
        if not files:
            raise ValueError(f"No protected source/native files for {module}")
        result["modules"][module] = {str(path): _sha256(path) for path in sorted(files)}
    return result


def verify(snapshot: Path, source_revision: str) -> None:
    if identity(source_revision) != json.loads(snapshot.read_text()):
        raise ValueError("A runtime installation changed the published SGLang stack")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("snapshot", "verify"))
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    if args.mode == "snapshot":
        args.snapshot.write_text(
            json.dumps(identity(args.source_revision), indent=2) + "\n"
        )
    else:
        verify(args.snapshot, args.source_revision)
        print("Published SGLang stack preserved; Ergo adapter files verified")


if __name__ == "__main__":
    main()
