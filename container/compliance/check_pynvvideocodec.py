# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Install guard for PyNvVideoCodec, run beside the install in the runtime images.

    PYTHONPATH=/tmp/compliance python3 -m compliance.check_pynvvideocodec --pinned 3.0.0

The pin is passed in, not read from the requirements file, and a test asserts the
two agree. What counts as denied comes from policy/codec_policy.yaml.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import os
import re
import sys
from importlib.metadata import distributions
from pathlib import Path

from .scan_codecs import CodecPolicy

DISTRIBUTION = "pynvvideocodec"
PACKAGE = "PyNvVideoCodec"
# An empty package directory passes the negative checks, so these must be present.
REQUIRED = ("libavformat", "libavutil")
DEFAULT_POLICY = Path(__file__).resolve().parent / "policy" / "codec_policy.yaml"


class GuardError(Exception):
    """A check failed; the message is what the build log shows."""


def _canonical(name: str | None) -> str:
    return re.sub(r"[-_.]+", "-", name or "").lower()


def check(pinned: str, policy: CodecPolicy, path: list[str] | None = None) -> None:
    """Raise GuardError unless exactly one pinned, policy-clean install is found.

    ``path`` replaces sys.path as the place distributions are looked up.
    """
    # All of sys.path, so a surviving base-image copy is counted too.
    installed = [
        d
        for d in distributions(**({} if path is None else {"path": path}))
        if _canonical(d.metadata["Name"]) == DISTRIBUTION
    ]
    versions = sorted(d.version for d in installed)
    print(f"{PACKAGE} distributions on sys.path:", versions)
    if len(installed) != 1:
        raise GuardError(f"expected exactly one {PACKAGE}, found {versions}")
    if versions[0] != pinned:
        raise GuardError(
            f"{PACKAGE} is {versions[0]}, but the requirements file pins {pinned}"
        )

    site = os.path.normpath(str(installed[0].locate_file("")))
    pkg = os.path.join(site, PACKAGE)
    # Walked, not globbed: ``**`` skips hidden dirs such as auditwheel's ``.libs/``.
    bundled = sorted(
        os.path.relpath(os.path.join(d, f), pkg)
        for d, _, files in os.walk(pkg)
        for f in fnmatch.filter(files, "lib*.so*")
    )
    print(f"{PACKAGE} bundles:", bundled)
    for required in REQUIRED:
        if not any(os.path.basename(n).startswith(required) for n in bundled):
            raise GuardError(
                f"{PACKAGE} bundles no {required}, so the checks below would "
                f"pass vacuously; found {bundled}"
            )
    # Match each denied family by prefix, as the old heredocs did, so a
    # build-suffixed name such as libavcodec_x.so.63 is caught too. The policy
    # waivers still apply.
    families = tuple(
        m.group(1)
        for g in policy.deny_globs
        if (m := re.fullmatch(r"\*\*/(lib[\w-]+?)(?:-\*)?\.so\*", g))
    )
    denied = [
        n
        for n in bundled
        if policy.violates(Path(pkg, n).as_posix())
        or (
            os.path.basename(n).startswith(families)
            and policy.classify(Path(pkg, n).as_posix())[0] == "violation"
        )
    ]
    if denied:
        raise GuardError(f"{PACKAGE} bundles libraries the codec gate denies: {denied}")

    # 2.x wheels install an FFmpeg source tarball as wheel data, under
    # <prefix>/external/ffmpeg (RECORD row ../../../external/ffmpeg/...); 3.0.0
    # ships none. A tarball there that the RECORD does not declare was left by
    # another install, such as the base image's copy.
    rows = [
        row
        for row in csv.reader((installed[0].read_text("RECORD") or "").splitlines())
        if row
    ]
    if not rows:
        # pip and uv always write one. Without it, zero declared tarballs and
        # zero on disk would pass vacuously.
        raise GuardError(
            f"{PACKAGE} has a missing or empty RECORD, so the tarball check "
            f"would pass vacuously"
        )
    prefix = os.path.normpath(os.path.join(site, os.pardir, os.pardir, os.pardir))
    external = os.path.join(prefix, "external", "ffmpeg")
    # Paths under external/ffmpeg, not basenames, so a tarball left in another
    # directory cannot stand in for the declared one.
    declared = sorted(
        os.path.relpath(os.path.normpath(os.path.join(site, row[0])), external)
        for row in rows
        if row[0].endswith((".tar.xz", ".tar.gz", ".tar.bz2"))
    )
    if len(declared) > 1:
        raise GuardError(
            f"expected at most one source tarball in the RECORD, found {declared}"
        )
    # Walked, not globbed, for the same reason as the libraries above.
    tarballs = sorted(
        os.path.relpath(os.path.join(d, f), external)
        for d, _, files in os.walk(external)
        for f in fnmatch.filter(files, "ffmpeg-*.tar.*")
    )
    print("bundled FFmpeg source tarballs under", external, "->", tarballs)
    if tarballs != declared:
        raise GuardError(
            f"expected the bundled FFmpeg source tarballs the RECORD declares "
            f"({declared}), found {tarballs}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--pinned", required=True, help="the version that must be installed"
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    args = parser.parse_args(argv)
    try:
        check(args.pinned, CodecPolicy.load(args.policy))
    except GuardError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
