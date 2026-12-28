# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep planner, operator, and global-discovery-mcs distroless bases at
v4.2.5 or newer.

The planner runtime stage starts from nvcr.io/nvidia/distroless/python at
`planner_runtime_image_tag` in `container/context.yaml`. The operator image
starts from nvcr.io/nvidia/distroless/go in `deploy/operator/Dockerfile`; the
global-discovery-mcs image uses the same base in
`deploy/global-discovery-mcs/Dockerfile`.
v4.2.5 is the first release of both bases with libc6 2.41-12+deb13u5,
libssl3t64 and openssl-provider-fips 3.5.10-1~deb13u1, and
`/usr/bin/shelless_ulimit` and `/usr/bin/sleep` built with Go 1.27.4. The
Python base also ships libkrb5-3 1.21.3-5+deb13u2, so none of these tags may
go below this release.

`container/context.yaml` is excluded by `.dockerignore`, so the cases skip in
the images that run this suite. The `distroless-base-tags` pre-commit hook runs
this module as a script against a checkout, where a missing file is an error,
as `test_ffmpeg_version_consistency.py` does. The checks raise `CheckFailed`
explicitly instead of using `assert`, so the hook also fails under `python -O`.
"""

import re
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.parallel,
]

ROOT = Path(__file__).resolve().parents[2]

CONTEXT = "container/context.yaml"
OPERATOR_DOCKERFILE = "deploy/operator/Dockerfile"
MCS_DOCKERFILE = "deploy/global-discovery-mcs/Dockerfile"

# First release of both bases with the libc6 and OpenSSL packages and Go helper
# builds above; the Python base also includes the krb5 package.
FLOOR = (4, 2, 5)

# The release part of a distroless tag: "3.13-v4.2.5" and "v4.2.5" both end in it.
_RELEASE = re.compile(r"(?:^|-)v(\d+)\.(\d+)\.(\d+)$")
_GO_BASE = re.compile(r"^FROM\s+nvcr\.io/nvidia/distroless/go:(\S+)\s*$", re.MULTILINE)


class CheckFailed(Exception):
    """A distroless base tag is below FLOOR or cannot be read."""


def _read(rel: str) -> str:
    path = ROOT / rel
    if not path.is_file():
        pytest.skip(f"{rel} is not staged in this image (.dockerignore)")
    return path.read_text(encoding="utf-8")


def _release(tag: str) -> tuple[int, int, int]:
    match = _RELEASE.search(tag)
    if not match:
        raise CheckFailed(f"cannot read a vX.Y.Z release from the tag {tag!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def planner_tag() -> str:
    try:
        tag = yaml.safe_load(_read(CONTEXT))["dynamo"]["planner_runtime_image_tag"]
    except (KeyError, TypeError) as exc:
        raise CheckFailed(f"{CONTEXT} has no dynamo.planner_runtime_image_tag") from exc
    return str(tag)


def go_tag(rel: str) -> str:
    tags = _GO_BASE.findall(_read(rel))
    if len(tags) != 1:
        raise CheckFailed(f"expected one distroless/go FROM in {rel}, found {tags}")
    return tags[0]


def check_floor() -> None:
    low = [
        f"{name} {tag}"
        for name, tag in (
            ("distroless/python", planner_tag()),
            ("distroless/go (operator)", go_tag(OPERATOR_DOCKERFILE)),
            (
                "distroless/go (global-discovery-mcs)",
                go_tag(MCS_DOCKERFILE),
            ),
        )
        if _release(tag) < FLOOR
    ]
    if low:
        floor = ".".join(str(part) for part in FLOOR)
        raise CheckFailed(f"below the v{floor} floor: {', '.join(low)}")


def test_distroless_bases_meet_the_floor() -> None:
    check_floor()


def test_release_parsing() -> None:
    assert _release("3.13-v4.2.5") == (4, 2, 5)
    assert _release("v4.10.0") == (4, 10, 0)
    assert _release("v4.10.0") > FLOOR
    assert _release("3.13-v4.1.10") < FLOOR
    with pytest.raises(CheckFailed):
        _release("latest")


def test_files_missing_from_the_image_skip(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    with pytest.raises(pytest.skip.Exception):
        test_distroless_bases_meet_the_floor()


def main() -> int:
    """Script entry point for the `distroless-base-tags` pre-commit hook."""
    for rel in (CONTEXT, OPERATOR_DOCKERFILE, MCS_DOCKERFILE):
        if not (ROOT / rel).is_file():
            print(f"ERROR: {rel} not found")
            return 1
    try:
        check_floor()
    except CheckFailed as exc:
        print(f"ERROR: {exc}")
        return 1
    print(
        f"distroless/python {planner_tag()}, "
        f"distroless/go operator {go_tag(OPERATOR_DOCKERFILE)}, "
        f"and distroless/go global-discovery-mcs {go_tag(MCS_DOCKERFILE)} "
        "are at or above the floor."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
