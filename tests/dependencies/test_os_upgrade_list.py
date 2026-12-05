# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the OS package refresh lists carrying the packages they must upgrade.

Each Ubuntu-based image has one `apt-get install --only-upgrade` step. The
packages every image shares are in `container/deps/os-upgrade-packages.txt`,
which the step bind-mounts and expands; image-specific packages follow the
expansion inline. A package that is not in an image's list keeps the base
image's build even after Ubuntu publishes a newer one.

The lists differ on purpose: only TensorRT-LLM upgrades ca-certificates, and
only the sidecar leaves out libbrotli1. So this checks every image's list
against the independent floor below and those two differences, instead of
comparing the lists with each other. Every step must both bind-mount and
expand the shared list, so a step that goes back to a literal list fails.

`.dockerignore` keeps `container/**/*.Dockerfile` out of the image build
contexts, so the template cases skip inside the images. The `os-upgrade-list`
pre-commit hook runs this module as a script against a checkout, where a missing
file is an error.
"""

import re
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.parallel,
]

ROOT = Path(__file__).resolve().parents[2]

SHARED_LIST = "container/deps/os-upgrade-packages.txt"
# The mount and expansion every caller writes, character for character.
SHARED_MOUNT = (
    "--mount=type=bind,source=./container/deps/os-upgrade-packages.txt,"
    "target=/tmp/os-upgrade-packages.txt,readonly"
)
SHARED_EXPANSION = "$(sed -e 's/#.*//' /tmp/os-upgrade-packages.txt)"

TRTLLM = "container/templates/trtllm_runtime.Dockerfile"
SIDECAR = "lib/sidecar/Dockerfile"

DOCKERFILES = (
    "container/templates/frontend.Dockerfile",
    "container/templates/sglang_runtime.Dockerfile",
    TRTLLM,
    "container/templates/vllm_runtime.Dockerfile",
    SIDECAR,
)

REQUIRED_PACKAGES = frozenset(
    {
        "apt",
        "apt-utils",
        "libapt-pkg6.0t64",
        "libglib2.0-0t64",
        "libgnutls30t64",
        "libperl5.38t64",
        "openssh-client",
        "openssh-server",
        "openssh-sftp-server",
        "perl",
        "perl-base",
        "perl-modules-5.38",
        "zlib1g",
        "zlib1g-dev",
    }
)

# One package (or the shared-list expansion) per continuation line, ending in
# `\`, `&& \`, `; \`, or nothing when the package ends the RUN.
_PACKAGE_LINE = re.compile(
    rf"^\s+({re.escape(SHARED_EXPANSION)}|[a-z0-9][a-z0-9.+-]*)"
    r"\s*(&&\s*|;\s*)?(\\)?\s*$"
)


def shared_packages(text: str) -> list[str]:
    """Return the names in the shared list, as `sed -e 's/#.*//'` leaves them."""
    return [word for line in text.splitlines() for word in line.split("#")[0].split()]


def upgrade_list(text: str, shared: list[str]) -> list[str]:
    """Return the packages of the one `--only-upgrade` install in a Dockerfile.

    The list must expand the shared list, and the same RUN must bind-mount it.
    """
    lines = text.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if "--only-upgrade" in line
        and "install" in line
        and not line.lstrip().startswith("#")
    ]
    if len(starts) != 1:
        raise AssertionError(
            f"expected one --only-upgrade install, found {len(starts)}"
        )
    run = max(i for i in range(starts[0] + 1) if lines[i].startswith("RUN "))
    # Docker drops comment lines inside a continued RUN, so they mount nothing.
    mounted = any(
        SHARED_MOUNT in line and not line.lstrip().startswith("#")
        for line in lines[run : starts[0]]
    )
    packages: list[str] = []
    expanded = False
    for line in lines[starts[0] + 1 :]:
        match = _PACKAGE_LINE.match(line)
        if not match:
            break
        if match.group(1) != SHARED_EXPANSION:
            packages.append(match.group(1))
        elif mounted:
            packages.extend(shared)
            expanded = True
        else:
            raise AssertionError(f"expands the shared list without {SHARED_MOUNT}")
        if match.group(2) or not match.group(3):
            break
    if not expanded:
        raise AssertionError(f"does not expand {SHARED_LIST}")
    return packages


def _problems(path: str) -> list[str]:
    shared = shared_packages((ROOT / SHARED_LIST).read_text(encoding="utf-8"))
    packages = set(upgrade_list((ROOT / path).read_text(encoding="utf-8"), shared))
    problems = []
    missing = sorted(REQUIRED_PACKAGES - packages)
    if missing:
        problems.append(f"--only-upgrade list lacks {missing}")
    if ("ca-certificates" in packages) != (path == TRTLLM):
        problems.append("only the TensorRT-LLM list upgrades ca-certificates")
    if ("libbrotli1" in packages) == (path == SIDECAR):
        problems.append("every list but the sidecar's upgrades libbrotli1")
    return problems


def test_a_list_can_end_with_a_semicolon() -> None:
    """A RUN that chains commands with `;` ends the list with `pkg; \\`."""
    text = (
        f"RUN {SHARED_MOUNT} \\\n"
        "    set -eu; \\\n"
        "    apt-get install -y --only-upgrade \\\n"
        f"        {SHARED_EXPANSION} \\\n"
        "        apt \\\n"
        "        zlib1g-dev; \\\n"
        "    ldconfig\n"
    )
    assert upgrade_list(text, ["gpg", "perl"]) == ["gpg", "perl", "apt", "zlib1g-dev"]
    with pytest.raises(AssertionError, match="without"):
        upgrade_list(text.replace(SHARED_MOUNT, "--mount=type=cache"), ["gpg"])
    with pytest.raises(AssertionError, match="does not expand"):
        upgrade_list(text.replace(SHARED_EXPANSION, "gpg"), ["gpg"])
    commented = text.replace(
        f"RUN {SHARED_MOUNT} \\\n", f"RUN \\\n    # {SHARED_MOUNT}\n"
    )
    with pytest.raises(AssertionError, match="without"):
        upgrade_list(commented, ["gpg"])


@pytest.mark.parametrize("path", DOCKERFILES)
def test_os_upgrade_lists_carry_required_packages(path: str) -> None:
    for required in (path, SHARED_LIST):
        if not (ROOT / required).is_file():
            pytest.skip(f"{required} is not in this image (.dockerignore)")
    problems = _problems(path)
    assert not problems, f"{path}: {problems}"


def main() -> int:
    """Check every file outside pytest, for the `os-upgrade-list` hook."""
    if not (ROOT / SHARED_LIST).is_file():
        print(f"ERROR: {SHARED_LIST}: file not found")
        return 1
    failures = []
    for path in DOCKERFILES:
        if not (ROOT / path).is_file():
            failures.append(f"{path}: file not found")
            continue
        try:
            problems = _problems(path)
        except AssertionError as exc:
            problems = [str(exc)]
        failures.extend(f"{path}: {problem}" for problem in problems)
    for failure in failures:
        print(f"ERROR: {failure}")
    if failures:
        return 1
    print(
        f"{len(DOCKERFILES)} --only-upgrade lists, read with {SHARED_LIST}, "
        f"carry all {len(REQUIRED_PACKAGES)} required packages."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
