# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the N-2 release window for the compatibility suite and its CI check."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

RELEASE_CATALOG = Path(__file__).with_name("n2") / "releases.json"

DEFAULT_RELEASE_LINE = "1.9"


@dataclass(frozen=True)
class VersionPair:
    name: str
    frontend: str
    worker: str


def required_release_lines(line: str) -> list[str]:
    major, minor = map(int, line.split("."))
    if minor < 2:
        raise ValueError("N-2 requires two preceding minor versions in the same major")
    return [f"{major}.{minor - age}" for age in (1, 2)]


def previous_release_lines(releases: dict, line: str) -> list[str]:
    required = required_release_lines(line)
    missing = [release for release in required if release not in releases]
    if missing:
        raise ValueError(
            f"N-2 release catalog for release line {line} is missing: "
            f"{', '.join(missing)}"
        )
    return required


def version_matrix(
    releases: dict, line: str, frontend: str, worker: str
) -> list[VersionPair]:
    pairs = []
    for age, release in enumerate(previous_release_lines(releases, line), start=1):
        previous = releases[release]
        pairs.extend(
            [
                VersionPair(f"old-frontend-{age}", previous["frontend"], worker),
                VersionPair(f"old-worker-{age}", frontend, previous["worker"]),
            ]
        )
    return pairs


def runtime_version(image: str) -> str:
    match = re.search(r":(\d+\.\d+\.\d+)(?:[-.@]|$)", image)
    if match is None:
        raise ValueError(f"Image tag must start with its runtime version: {image}")
    return match[1]


def stable_versions(tags: list[str]) -> list[tuple[int, int, int]]:
    return sorted(
        {
            (int(match[1]), int(match[2]), int(match[3]))
            for tag in tags
            if (match := re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", tag))
        },
        reverse=True,
    )


def next_nightly_release_line(versions: list[tuple[int, int, int]]) -> str:
    if not versions:
        raise ValueError("No published stable Dynamo release was found")
    major, minor, _ = versions[0]
    return f"{major}.{minor + 1}"


def nightly_release_line(stable_tags: list[str]) -> str:
    expected = next_nightly_release_line(stable_versions(stable_tags))
    if DEFAULT_RELEASE_LINE != expected:
        raise ValueError(
            f"N-2 nightly window is stale: expected {expected}, configured "
            f"{DEFAULT_RELEASE_LINE}. Update DEFAULT_RELEASE_LINE and the historical "
            "image pins in tests/deploy/n2/releases.json."
        )
    return expected


def validate_candidate_images(line: str, frontend: str, worker: str) -> None:
    for component, image in (("frontend", frontend), ("worker", worker)):
        candidate_line = runtime_version(image).rsplit(".", 1)[0]
        if candidate_line != line:
            raise ValueError(
                f"N-2 {component} candidate {image} is on release line "
                f"{candidate_line}, but the selected window is {line}"
            )


def historical_images(releases: dict, line: str) -> list[str]:
    images = []
    for release in previous_release_lines(releases, line):
        for component in ("frontend", "worker"):
            image = releases[release].get(component)
            if not isinstance(image, str) or not image:
                raise ValueError(
                    f"N-2 release {release} is missing its {component} image"
                )
            version = runtime_version(image)
            if version.rsplit(".", 1)[0] != release:
                raise ValueError(
                    f"N-2 release {release} pins {component} to {image}, "
                    f"which belongs to release line {version.rsplit('.', 1)[0]}"
                )
            images.append(image)
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release-line",
        help="Explicit window; otherwise read published stable tags from stdin",
    )
    parser.add_argument("--frontend-tag")
    parser.add_argument("--worker-tag")
    args = parser.parse_args()
    try:
        line = args.release_line or DEFAULT_RELEASE_LINE
        if args.frontend_tag is not None or args.worker_tag is not None:
            if not args.frontend_tag or not args.worker_tag:
                raise ValueError("N-2 requires both frontend and worker candidate tags")
            validate_candidate_images(
                line, f"frontend:{args.frontend_tag}", f"worker:{args.worker_tag}"
            )
        if not args.release_line:
            nightly_release_line(sys.stdin.read().splitlines())
        releases = json.loads(RELEASE_CATALOG.read_text())
        images = historical_images(releases, line)
    except ValueError as error:
        sys.exit(str(error))
    print(f"N-2 compatibility release line: {line}", file=sys.stderr)
    print(*images, sep="\n")


if __name__ == "__main__":
    main()
