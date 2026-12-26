# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a nightly N-2 update once the stable images are publicly available."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

from tests.deploy import n2_matrix

NGC = "nvcr.io/nvidia/ai-dynamo"


def manifest_available(image: str) -> bool:
    result = subprocess.run(
        ["docker", "manifest", "inspect", image],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode == 0:
        return True
    error = result.stderr.strip()
    if any(
        message in error.lower()
        for message in ("no such manifest", "manifest unknown", "manifest not found")
    ):
        return False
    raise ValueError(f"Unable to inspect {image}: {error}")


def plan_update(
    line: str, stable_tags: list[str], releases: dict
) -> tuple[dict | None, str]:
    versions = n2_matrix.stable_versions(stable_tags)
    expected = n2_matrix.next_nightly_release_line(versions)
    if line != expected:
        return (
            None,
            f"Waiting for main ({line}) and published releases ({expected}) to align.",
        )
    current = n2_matrix.DEFAULT_RELEASE_LINE
    if line == current:
        return None, f"The N-2 window is already {line}."
    if tuple(map(int, line.split("."))) < tuple(map(int, current.split("."))):
        raise ValueError(
            f"Refusing to move the N-2 window backwards from {current} to {line}"
        )

    updated = releases.copy()
    for predecessor in n2_matrix.required_release_lines(line):
        if predecessor in updated:
            continue
        version = next(
            (
                f"{major}.{minor}.{patch}"
                for major, minor, patch in versions
                if f"{major}.{minor}" == predecessor
            ),
            None,
        )
        if version is None:
            return None, f"Waiting for a stable release on line {predecessor}."
        updated[predecessor] = {
            "frontend": f"{NGC}/dynamo-frontend:{version}",
            "worker": f"{NGC}/sglang-runtime:{version}",
        }

    missing = [
        image
        for image in n2_matrix.historical_images(updated, line)
        if not manifest_available(image)
    ]
    if missing:
        return None, f"Waiting for public manifests: {', '.join(missing)}."
    return updated, f"Ready to advance the N-2 window to {line}."


def main() -> None:
    workspace = tomllib.loads(Path("Cargo.toml").read_text())
    line = workspace["workspace"]["package"]["version"].rsplit(".", 1)[0]
    catalog = n2_matrix.RELEASE_CATALOG
    releases = json.loads(catalog.read_text())
    try:
        updated, message = plan_update(line, sys.stdin.read().splitlines(), releases)
    except (ValueError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))

    if updated is not None:
        matrix = Path(n2_matrix.__file__)
        old_setting = f'DEFAULT_RELEASE_LINE = "{n2_matrix.DEFAULT_RELEASE_LINE}"'
        contents = matrix.read_text()
        if contents.count(old_setting) != 1:
            sys.exit("Could not find the N-2 default release line")
        entries = [
            f"  {json.dumps(release)}: {json.dumps(images)}"
            for release, images in updated.items()
        ]
        catalog.write_text("{\n" + ",\n".join(entries) + "\n}\n")
        matrix.write_text(
            contents.replace(old_setting, f'DEFAULT_RELEASE_LINE = "{line}"')
        )

    print(
        json.dumps({"line": line, "changed": updated is not None, "message": message})
    )


if __name__ == "__main__":
    main()
