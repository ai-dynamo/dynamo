#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Count the layers of a pushed image, per platform.

Docker's classic image store refuses to pull an image with more than 125
layers ("failed to register layer: max depth exceeded"). The build job runs
this script after the push, and the test image carries the result, so that
tests/dependencies/test_image_layer_count.py can fail the pipeline after the
tests ran.

Prints one line such as "amd64=80,arm64=80". With --github, it also writes
`layers=<that line>` to $GITHUB_OUTPUT, a table to $GITHUB_STEP_SUMMARY, and a
warning annotation for each platform over --max.

Usage: count_image_layers.py [--github] [--max N] IMAGE_REF
"""

import argparse
import json
import os
import subprocess
import sys

# Keep equal to MAX_IMAGE_LAYERS in tests/dependencies/test_image_layer_count.py.
MAX_IMAGE_LAYERS = 110


def _raw_manifest(ref: str) -> dict:
    out = subprocess.run(
        ["docker", "buildx", "imagetools", "inspect", "--raw", ref],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)


def count_layers(ref: str, fetch=_raw_manifest) -> dict[str, int]:
    """Return {architecture: layer count} for every image platform of ref."""
    top = fetch(ref)
    if "manifests" not in top:
        return {"default": len(top["layers"])}
    repo = ref.split("@", 1)[0]
    if ":" in repo.rsplit("/", 1)[-1]:
        repo = repo.rsplit(":", 1)[0]
    counts = {}
    for entry in top["manifests"]:
        platform = entry.get("platform", {})
        arch = platform.get("architecture", "unknown")
        # BuildKit attestation manifests carry the platform unknown/unknown.
        if arch == "unknown":
            continue
        if platform.get("variant"):
            arch = f"{arch}/{platform['variant']}"
        counts[arch] = len(fetch(f"{repo}@{entry['digest']}")["layers"])
    if not counts:
        raise ValueError(f"{ref}: the index lists no image platform")
    return counts


def format_counts(counts: dict[str, int]) -> str:
    return ",".join(f"{arch}={n}" for arch, n in sorted(counts.items()))


def _append(path_var: str, text: str) -> None:
    path = os.environ.get(path_var)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("image_ref")
    parser.add_argument("--max", type=int, default=MAX_IMAGE_LAYERS)
    parser.add_argument("--github", action="store_true")
    args = parser.parse_args()

    try:
        counts = count_layers(args.image_ref)
    except (subprocess.CalledProcessError, ValueError, KeyError) as e:
        detail = getattr(e, "stderr", None) or str(e)
        print(f"cannot count the layers of {args.image_ref}: {detail.strip()}")
        return 1
    line = format_counts(counts)
    print(line)
    if not args.github:
        return 0

    _append("GITHUB_OUTPUT", f"layers={line}\n")
    rows = "".join(
        f"| {arch} | {n} | {'over' if n > args.max else 'ok'} |\n"
        for arch, n in sorted(counts.items())
    )
    _append(
        "GITHUB_STEP_SUMMARY",
        f"### Image layers (limit {args.max})\n\n`{args.image_ref}`\n\n"
        f"| Platform | Layers | Status |\n|---|---|---|\n{rows}\n",
    )
    for arch, n in sorted(counts.items()):
        if n > args.max:
            print(
                f"::warning title=Too many image layers::{arch} image has {n} "
                f"layers, over the limit of {args.max}. Docker's classic image "
                "store cannot pull an image with more than 125 layers."
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
